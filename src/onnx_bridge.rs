use crate::checker::{OnnxIoMeta, OnnxMetadataProvider};
use std::path::Path;

pub struct OnnxIrProvider;

#[cfg(feature = "onnx")]
impl OnnxMetadataProvider for OnnxIrProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        use onnx_ir::OnnxGraphBuilder;

        let graph = OnnxGraphBuilder::new()
            .parse_file(path)
            .map_err(|e| format!("failed to parse ONNX '{}': {}", path, e))?;

        if graph.inputs.is_empty() || graph.outputs.is_empty() {
            return Err(format!("ONNX '{}' must have at least one input and output", path));
        }

        let (input_shape, input_dtype) = extract_tensor(&graph.inputs[0].ty, "input", path)?;
        let (output_shape, output_dtype) = extract_tensor(&graph.outputs[0].ty, "output", path)?;

        Ok(OnnxIoMeta { input_shape, input_dtype, output_shape, output_dtype })
    }
}

#[cfg(feature = "onnx")]
fn extract_tensor(
    ty: &onnx_ir::ir::ArgType,
    role: &str,
    path: &str,
) -> Result<(Vec<usize>, crate::ast::DType), String> {
    use crate::ast::DType;
    use onnx_ir::ir::{ArgType, DType as IrDType};

    let t = match ty {
        ArgType::Tensor(t) => t,
        other => return Err(format!("{} of '{}' is not a tensor ({:?})", role, path, other)),
    };

    let dims = t
        .static_shape
        .as_ref()
        .ok_or_else(|| format!("{} of '{}' has no static shape metadata", role, path))?;

    let shape: Vec<usize> = dims
        .iter()
        .map(|d| match d {
            Some(n) if *n > 0 => Some(*n),
            _ => None,
        })
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| format!("{} of '{}' contains dynamic dimensions ({:?})", role, path, dims))?;

    let dtype = match t.dtype {
        IrDType::F32 => DType::F32,
        IrDType::F64 => DType::F64,
        IrDType::U8 => DType::U8,
        IrDType::U32 => DType::U32,
        other => return Err(format!("unsupported {} dtype {:?} in '{}'", role, other, path)),
    };

    Ok((shape, dtype))
}

#[cfg(feature = "onnx")]
pub fn emit_burn_onnx_model(
    onnx_path: &str,
    models_dir: &Path,
    weights_dir: &Path,
) -> Result<String, String> {
    use burn_onnx::{LoadStrategy, ModelGen};
    use std::fs;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let raw_stem = Path::new(onnx_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid ONNX path '{}'", onnx_path))?;
    let mod_stem = raw_stem.replace('-', "_");

    fs::create_dir_all(models_dir).map_err(|e| format!("mkdir failed: {}", e))?;
    fs::create_dir_all(weights_dir).map_err(|e| format!("mkdir failed: {}", e))?;

    let out_str = models_dir
        .to_str()
        .ok_or_else(|| "models_dir is not valid UTF-8".to_string())?;

    catch_unwind(AssertUnwindSafe(|| {
        ModelGen::new()
            .input(onnx_path)
            .out_dir(out_str)
            .load_strategy(LoadStrategy::Bytes)
            .run_from_cli();
    }))
    .map_err(|_| format!("burn-onnx codegen panicked for '{}'", onnx_path))?;

    let bpk_src = models_dir.join(format!("{}.bpk", raw_stem));
    let bpk_alt = models_dir.join(format!("{}.bpk", mod_stem));
    let src_file = if bpk_src.exists() {
        Some(bpk_src)
    } else if bpk_alt.exists() {
        Some(bpk_alt)
    } else {
        None
    };
    if let Some(src) = src_file {
        let dst = weights_dir.join(format!("{}.bpk", mod_stem));
        if fs::rename(&src, &dst).is_err() {
            fs::copy(&src, &dst).map_err(|e| format!("failed to copy weight file: {}", e))?;
            let _ = fs::remove_file(&src);
        }
    }

    Ok(mod_stem)
}

#[cfg(not(feature = "onnx"))]
impl OnnxMetadataProvider for OnnxIrProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        Err(format!("ONNX inspection requires `--features onnx`; cannot inspect '{}'", path))
    }
}

#[cfg(not(feature = "onnx"))]
#[allow(dead_code)]
pub fn emit_burn_onnx_model(
    _onnx_path: &str,
    _models_dir: &Path,
    _weights_dir: &Path,
) -> Result<String, String> {
    Err("burn-onnx emission requires `--features onnx`".into())
}
