use crate::ast::PipelineDef;
use crate::codegen::to_pascal;

pub fn emit_workspace_cargo() -> String {
    r#"[workspace]
resolver = "2"
members = ["core", "bindings/python", "bindings/wasm", "bindings/c"]
"#.to_string()
}

pub fn emit_core_cargo() -> String {
    r#"[package]
name = "pipeline-core"
version = "0.1.0"
edition = "2021"

[dependencies]
burn = { version = "~0.22", default-features = false, features = ["flex", "simd", "store"] }
burn-store = { version = "~0.22", default-features = false }
libm = "0.2"
"#.to_string()
}

pub fn emit_core_resize() -> String {
    r#"use alloc::{vec, vec::Vec};
use crate::runtime::PipelineError;

const PRECISION_BITS: u32 = 22; // 32 - 8 - 2, matching Pillow < 13.0 Resample.c
const HALF_UNIT: i32 = 1 << (PRECISION_BITS - 1);

#[inline]
fn abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline]
fn ceil_pos_usize(x: f64) -> usize {
    let i = x as usize;
    if (i as f64) < x { i + 1 } else { i }
}

#[inline]
fn bilinear_filter(x: f64) -> f64 {
    let ax = abs_f64(x);
    if ax < 1.0 { 1.0 - ax } else { 0.0 }
}

#[inline]
fn clip8(v: i32) -> u8 {
    let shifted = v >> PRECISION_BITS;
    if shifted <= 0 { 0 } else if shifted >= 255 { 255 } else { shifted as u8 }
}

struct CoeffTable {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    coeffs: Vec<i32>,
}

fn precompute_bilinear_coeffs(in_size: usize, out_size: usize) -> CoeffTable {
    let scale = (in_size as f64) / (out_size as f64);
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filterscale;
    let ksize = ceil_pos_usize(support) * 2 + 1;
    let ss = 1.0 / filterscale;
    let fp_scale = (1u32 << PRECISION_BITS) as f64;

    let mut bounds = Vec::with_capacity(out_size);
    let mut coeffs = vec![0i32; out_size * ksize];
    let mut tmp = vec![0.0f64; ksize];

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin_f = center - support + 0.5;
        let xmin = if xmin_f <= 0.0 { 0 } else { xmin_f as usize };
        let xmax = ((center + support + 0.5) as usize).min(in_size);
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));

        let mut ww = 0.0f64;
        for x in 0..count {
            let w = bilinear_filter((((x + xmin) as f64) - center + 0.5) * ss);
            tmp[x] = w;
            ww += w;
        }

        let base = xx * ksize;
        if ww != 0.0 {
            for x in 0..count {
                let v = (tmp[x] / ww) * fp_scale;
                coeffs[base + x] = if v < 0.0 { (v - 0.5) as i32 } else { (v + 0.5) as i32 };
            }
        }
    }

    CoeffTable { ksize, bounds, coeffs }
}

fn resample_horizontal<const C: usize>(
    src: &[u8], in_h: usize, in_w: usize, out_w: usize, table: &CoeffTable,
) -> Vec<u8> {
    let mut dst = vec![0u8; in_h * out_w * C];
    let ksize = table.ksize;
    for y in 0..in_h {
        let row_src = &src[y * in_w * C..];
        let row_dst = &mut dst[y * out_w * C..];
        for ox in 0..out_w {
            let (xmin, count) = table.bounds[ox];
            let k = &table.coeffs[ox * ksize..ox * ksize + count];
            let mut acc = [HALF_UNIT; C];
            for i in 0..count {
                let coeff = k[i];
                let px = &row_src[(xmin + i) * C..];
                for c in 0..C { acc[c] += (px[c] as i32) * coeff; }
            }
            let out_px = &mut row_dst[ox * C..];
            for c in 0..C { out_px[c] = clip8(acc[c]); }
        }
    }
    dst
}

fn resample_vertical<const C: usize>(
    src: &[u8], in_h: usize, width: usize, out_h: usize, table: &CoeffTable,
) -> Vec<u8> {
    let mut dst = vec![0u8; out_h * width * C];
    let ksize = table.ksize;
    let row_stride = width * C;
    for oy in 0..out_h {
        let (ymin, count) = table.bounds[oy];
        let k = &table.coeffs[oy * ksize..oy * ksize + count];
        let dst_row = &mut dst[oy * row_stride..];
        for x in 0..width {
            let mut acc = [HALF_UNIT; C];
            let col_off = x * C;
            for i in 0..count {
                let coeff = k[i];
                let px = &src[(ymin + i) * row_stride + col_off..];
                for c in 0..C { acc[c] += (px[c] as i32) * coeff; }
            }
            let out_px = &mut dst_row[col_off..];
            for c in 0..C { out_px[c] = clip8(acc[c]); }
        }
    }
    dst
}

fn dispatch_resize<const C: usize>(
    src: &[u8], in_h: usize, in_w: usize, out_h: usize, out_w: usize,
) -> Vec<u8> {
    if in_h == out_h && in_w == out_w { return src.to_vec(); }
    if in_w == out_w {
        let vt = precompute_bilinear_coeffs(in_h, out_h);
        return resample_vertical::<C>(src, in_h, in_w, out_h, &vt);
    }
    if in_h == out_h {
        let ht = precompute_bilinear_coeffs(in_w, out_w);
        return resample_horizontal::<C>(src, in_h, in_w, out_w, &ht);
    }
    let ht = precompute_bilinear_coeffs(in_w, out_w);
    let temp = resample_horizontal::<C>(src, in_h, in_w, out_w, &ht);
    let vt = precompute_bilinear_coeffs(in_h, out_h);
    resample_vertical::<C>(&temp, in_h, out_w, out_h, &vt)
}

pub fn resize_pillow12_bilinear(
    src: &[u8], in_h: usize, in_w: usize, channels: usize, out_h: usize, out_w: usize,
) -> Result<Vec<u8>, PipelineError> {
    if in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 { return Err(PipelineError::ZeroDimension); }
    let expected = in_h
        .checked_mul(in_w)
        .and_then(|v| v.checked_mul(channels))
        .ok_or(PipelineError::SizeOverflow)?;
    let _ = out_h
        .checked_mul(out_w)
        .and_then(|v| v.checked_mul(channels))
        .ok_or(PipelineError::SizeOverflow)?;
    if src.len() != expected { return Err(PipelineError::LengthMismatch); }
    match channels {
        1 => Ok(dispatch_resize::<1>(src, in_h, in_w, out_h, out_w)),
        3 => Ok(dispatch_resize::<3>(src, in_h, in_w, out_h, out_w)),
        _ => Err(PipelineError::UnsupportedChannels),
    }
}
"#.to_string()
}

pub fn emit_core_runtime() -> String {
    r#"use alloc::{vec, vec::Vec};
use burn::tensor::{Device, Tensor, TensorData};
use core::cmp::Ordering;

pub use crate::resize::resize_pillow12_bilinear;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineError {
    ZeroDimension,
    SizeOverflow,
    InvalidShape,
    InvalidAxis,
    LengthMismatch,
    UnsupportedChannels,
}

#[derive(Debug, Clone)]
pub struct TensorBuf {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

pub fn scale_unit(src: &[u8], shape: &[usize]) -> TensorBuf {
    let data = src.iter().map(|&px| (px as f32) / 255.0_f32).collect();
    TensorBuf { data, shape: shape.to_vec() }
}

pub fn normalize(mut t: TensorBuf, mean: &[f32], std: &[f32], ch_axis: usize) -> Result<TensorBuf, PipelineError> {
    if ch_axis >= t.shape.len() || t.shape[ch_axis] != mean.len() { return Err(PipelineError::InvalidShape); }
    let inner: usize = t.shape[ch_axis + 1..].iter().product();
    let channels = t.shape[ch_axis];
    for (idx, v) in t.data.iter_mut().enumerate() {
        let c = (idx / inner) % channels;
        *v = (*v - mean[c]) / std[c];
    }
    Ok(t)
}

pub fn permute(t: TensorBuf, axes: &[usize]) -> Result<TensorBuf, PipelineError> {
    let rank = t.shape.len();
    if axes.len() != rank { return Err(PipelineError::InvalidShape); }
    let mut old_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() { old_strides[i] = old_strides[i + 1] * t.shape[i + 1]; }
    let new_shape: Vec<usize> = axes.iter().map(|&a| t.shape[a]).collect();
    let mut out = vec![0.0_f32; t.data.len()];
    let mut coords = vec![0usize; rank];
    for (flat, slot) in out.iter_mut().enumerate() {
        let mut rem = flat;
        for d in (0..rank).rev() { coords[d] = rem % new_shape[d]; rem /= new_shape[d]; }
        let mut src_idx = 0usize;
        for (new_d, &old_d) in axes.iter().enumerate() { src_idx += coords[new_d] * old_strides[old_d]; }
        *slot = t.data[src_idx];
    }
    Ok(TensorBuf { data: out, shape: new_shape })
}

pub fn unsqueeze(mut t: TensorBuf, axis: usize) -> Result<TensorBuf, PipelineError> {
    if axis > t.shape.len() { return Err(PipelineError::InvalidAxis); }
    t.shape.insert(axis, 1);
    Ok(t)
}

pub fn squeeze(mut t: TensorBuf, axis: usize) -> Result<TensorBuf, PipelineError> {
    if axis >= t.shape.len() || t.shape[axis] != 1 { return Err(PipelineError::InvalidAxis); }
    t.shape.remove(axis);
    Ok(t)
}

pub fn to_burn_tensor<const D: usize>(buf: TensorBuf, device: &Device) -> Tensor<D> {
    Tensor::<D>::from_data(TensorData::new(buf.data, buf.shape), device)
}

pub fn from_burn_tensor<const D: usize>(t: Tensor<D>, expected: &[usize]) -> Result<TensorBuf, PipelineError> {
    let data = t.into_data().try_into_vec::<f32>().map_err(|_| PipelineError::InvalidShape)?;
    let expected_len: usize = expected.iter().product();
    if data.len() != expected_len { return Err(PipelineError::InvalidShape); }
    Ok(TensorBuf { data, shape: expected.to_vec() })
}

pub fn softmax(mut t: TensorBuf, axis: usize) -> Result<TensorBuf, PipelineError> {
    if t.shape.len() != 1 || axis != 0 { return Err(PipelineError::InvalidAxis); }
    let max_v = t.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in &mut t.data { *v = libm::expf(*v - max_v); sum += *v; }
    for v in &mut t.data { *v /= sum; }
    Ok(t)
}

pub fn topk<T, F>(t: &TensorBuf, k: usize, map: F) -> Result<Vec<T>, PipelineError>
where
    F: Fn(u32, f32) -> T,
{
    if t.shape.len() != 1 || k > t.data.len() { return Err(PipelineError::InvalidShape); }
    let mut indexed: Vec<(u32, f32)> = t.data.iter().enumerate().map(|(i, &s)| (i as u32, s)).collect();
    indexed.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    });
    Ok(indexed.into_iter().take(k).map(|(id, s)| map(id, s)).collect())
}
"#.to_string()
}

pub fn emit_python_cargo() -> String {
    r#"[package]
name = "pipeline-python"
version = "0.1.0"
edition = "2021"

[lib]
name = "pipeline"
crate-type = ["cdylib"]

[dependencies]
pipeline-core = { path = "../../core" }
pyo3 = { version = "0.30", features = ["extension-module"] }
"#.to_string()
}

pub fn emit_python_binding(pipe: &PipelineDef) -> String {
    let session = format!("{}Session", to_pascal(&pipe.name));
    format!(
        r#"use pyo3::prelude::*;

#[pymodule]
mod pipeline {{
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyclass(unsendable)]
    struct {session} {{
        inner: pipeline_core::{session},
    }}

    #[pymethods]
    impl {session} {{
        #[new]
        fn new(model_bytes: &[u8]) -> Self {{
            Self {{ inner: pipeline_core::{session}::from_bytes(model_bytes) }}
        }}

        fn run(&self, pixels: &[u8], height: usize, width: usize) -> PyResult<Vec<(u32, f32)>> {{
            let preds = self
                .inner
                .run(pixels, height, width)
                .map_err(|e| PyValueError::new_err(format!("pipeline error: {{:?}}", e)))?;
            Ok(preds.into_iter().map(|p| (p.class_id, p.score)).collect())
        }}
    }}

    #[pyfunction]
    fn {name}(pixels: &[u8], height: usize, width: usize, model_bytes: &[u8]) -> PyResult<Vec<(u32, f32)>> {{
        let preds = pipeline_core::{name}(pixels, height, width, model_bytes)
            .map_err(|e| PyValueError::new_err(format!("pipeline error: {{:?}}", e)))?;
        Ok(preds.into_iter().map(|p| (p.class_id, p.score)).collect())
    }}
}}
"#,
        name = pipe.name,
        session = session
    )
}

pub fn emit_wasm_cargo() -> String {
    r#"[package]
name = "pipeline-wasm"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
pipeline-core = { path = "../../core" }
wasm-bindgen = "0.2"

[package.metadata.wasm-pack.profile.release]
wasm-opt = [
    "-O",
    "--enable-simd",
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "--enable-sign-ext",
    "--enable-reference-types",
    "--enable-multivalue",
]
"#.to_string()
}

pub fn emit_wasm_binding(pipe: &PipelineDef) -> String {
    let session = format!("{}Session", to_pascal(&pipe.name));
    format!(
        r#"use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct JsPrediction {{
    pub class_id: u32,
    pub score: f32,
}}

#[wasm_bindgen]
pub struct Wasm{session} {{
    inner: pipeline_core::{session},
}}

#[wasm_bindgen]
impl Wasm{session} {{
    #[wasm_bindgen(constructor)]
    pub fn new(model_bytes: &[u8]) -> Self {{
        Self {{ inner: pipeline_core::{session}::from_bytes(model_bytes) }}
    }}

    pub fn run(&self, pixels: &[u8], height: usize, width: usize) -> Result<Vec<JsPrediction>, JsValue> {{
        let preds = self
            .inner
            .run(pixels, height, width)
            .map_err(|e| JsValue::from_str(&format!("pipeline error: {{:?}}", e)))?;
        Ok(preds.into_iter().map(|p| JsPrediction {{ class_id: p.class_id, score: p.score }}).collect())
    }}
}}

#[wasm_bindgen]
pub fn {name}(pixels: &[u8], height: usize, width: usize, model_bytes: &[u8]) -> Result<Vec<JsPrediction>, JsValue> {{
    let preds = pipeline_core::{name}(pixels, height, width, model_bytes)
        .map_err(|e| JsValue::from_str(&format!("pipeline error: {{:?}}", e)))?;
    Ok(preds.into_iter().map(|p| JsPrediction {{ class_id: p.class_id, score: p.score }}).collect())
}}
"#,
        name = pipe.name,
        session = session
    )
}

pub fn emit_c_cargo() -> String {
    r#"[package]
name = "pipeline-c"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "staticlib"]

[dependencies]
pipeline-core = { path = "../../core" }
"#.to_string()
}

pub fn emit_c_binding(pipe: &PipelineDef) -> String {
    let session = format!("{}Session", to_pascal(&pipe.name));
    format!(
        r#"use core::slice;
use pipeline_core::{{Prediction, {session}}};
use std::panic::{{catch_unwind, AssertUnwindSafe}};

#[no_mangle]
pub unsafe extern "C" fn {name}_session_create(
    model_bytes: *const u8, model_len: usize,
) -> *mut {session} {{
    if model_bytes.is_null() {{ return core::ptr::null_mut(); }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let mb = slice::from_raw_parts(model_bytes, model_len);
        Box::into_raw(Box::new({session}::from_bytes(mb)))
    }}));
    res.unwrap_or(core::ptr::null_mut())
}}

#[no_mangle]
pub unsafe extern "C" fn {name}_session_run(
    session: *const {session},
    pixels: *const u8, pixels_len: usize, height: usize, width: usize,
    out_buf: *mut Prediction, out_cap: usize,
) -> isize {{
    if session.is_null() || pixels.is_null() || out_buf.is_null() {{ return -1; }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let sess = &*session;
        let px = slice::from_raw_parts(pixels, pixels_len);
        match sess.run(px, height, width) {{
            Ok(preds) => {{
                let n = preds.len().min(out_cap);
                for (i, p) in preds.into_iter().take(n).enumerate() {{ *out_buf.add(i) = p; }}
                n as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}

#[no_mangle]
pub unsafe extern "C" fn {name}_session_free(session: *mut {session}) {{
    if !session.is_null() {{
        let _ = catch_unwind(AssertUnwindSafe(|| {{
            drop(Box::from_raw(session));
        }}));
    }}
}}

#[no_mangle]
pub unsafe extern "C" fn {name}_c(
    pixels: *const u8, pixels_len: usize, height: usize, width: usize,
    model_bytes: *const u8, model_len: usize, out_buf: *mut Prediction, out_cap: usize,
) -> isize {{
    if pixels.is_null() || model_bytes.is_null() || out_buf.is_null() {{ return -1; }}
    let res = catch_unwind(AssertUnwindSafe(|| {{
        let px = slice::from_raw_parts(pixels, pixels_len);
        let mb = slice::from_raw_parts(model_bytes, model_len);
        match pipeline_core::{name}(px, height, width, mb) {{
            Ok(preds) => {{
                let n = preds.len().min(out_cap);
                for (i, p) in preds.into_iter().take(n).enumerate() {{ *out_buf.add(i) = p; }}
                n as isize
            }}
            Err(_) => -2,
        }}
    }}));
    res.unwrap_or(-3)
}}
"#,
        name = pipe.name,
        session = session
    )
}
