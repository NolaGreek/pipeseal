use pipeseal_zir::{CapSpec, DType, Diagnostic, Dim, HostManifest, Program, ValueType};
use std::path::Path;

/// Static input/output metadata extracted from an ONNX graph (or mock provider).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxIoMeta {
    pub input_shape: Vec<usize>,
    pub input_dtype: DType,
    pub output_shape: Vec<usize>,
    pub output_dtype: DType,
}

/// Provider interface for inspecting static ONNX tensor contracts before codegen.
pub trait OnnxMetadataProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String>;
}

/// Offline deterministic provider used in `--mock` mode and zero-network unit tests.
pub struct MockOnnxProvider;

impl OnnxMetadataProvider for MockOnnxProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        if path.ends_with("mobilenetv3_small.onnx") {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 3, 224, 224],
                input_dtype: DType::F32,
                output_shape: vec![1, 1000],
                output_dtype: DType::F32,
            })
        } else if path.ends_with("mobilenetv3_small_b4.onnx") {
            Ok(OnnxIoMeta {
                input_shape: vec![4, 3, 224, 224],
                input_dtype: DType::F32,
                output_shape: vec![4, 1000],
                output_dtype: DType::F32,
            })
        } else if path.ends_with("video_cnn3d.onnx") {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 3, 4, 32, 32],
                input_dtype: DType::F32,
                output_shape: vec![1, 10],
                output_dtype: DType::F32,
            })
        } else if path.ends_with("gray_net.onnx") {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 1, 64, 64],
                input_dtype: DType::F32,
                output_shape: vec![1, 10],
                output_dtype: DType::F32,
            })
        } else {
            Err(format!(
                "mock ONNX provider does not know '{}'; pass a real model with `--features onnx`",
                path
            ))
        }
    }
}

/// Live `onnx-ir` 0.22 metadata provider (active when compiled with `--features onnx`).
pub struct OnnxIrProvider;

#[cfg(feature = "onnx")]
impl OnnxMetadataProvider for OnnxIrProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        use onnx_ir::OnnxGraphBuilder;

        let graph = OnnxGraphBuilder::new()
            .parse_file(path)
            .map_err(|e| format!("failed to parse ONNX '{}': {}", path, e))?;

        if graph.inputs.is_empty() || graph.outputs.is_empty() {
            return Err(format!(
                "ONNX '{}' must have at least one input and output",
                path
            ));
        }

        let (input_shape, input_dtype) = extract_tensor(&graph.inputs[0].ty, "input", path)?;
        let (output_shape, output_dtype) = extract_tensor(&graph.outputs[0].ty, "output", path)?;

        Ok(OnnxIoMeta {
            input_shape,
            input_dtype,
            output_shape,
            output_dtype,
        })
    }
}

#[cfg(feature = "onnx")]
fn extract_tensor(
    ty: &onnx_ir::ir::ArgType,
    role: &str,
    path: &str,
) -> Result<(Vec<usize>, DType), String> {
    use onnx_ir::ir::{ArgType, DType as IrDType};

    let t = match ty {
        ArgType::Tensor(t) => t,
        other => {
            return Err(format!(
                "{} of '{}' is not a tensor ({:?})",
                role, path, other
            ))
        }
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
        .ok_or_else(|| {
            format!(
                "{} of '{}' contains dynamic dimensions ({:?})",
                role, path, dims
            )
        })?;

    let dtype = match t.dtype {
        IrDType::F32 => DType::F32,
        IrDType::U8 => DType::U8,
        other => {
            return Err(format!(
                "unsupported {} dtype {:?} in '{}'",
                role, other, path
            ))
        }
    };

    Ok((shape, dtype))
}

#[cfg(not(feature = "onnx"))]
impl OnnxMetadataProvider for OnnxIrProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        Err(format!(
            "ONNX inspection requires `--features onnx`; cannot inspect '{}'",
            path
        ))
    }
}

fn check_tensor_against_onnx(
    expected: &ValueType,
    actual_shape: &[usize],
    actual_dtype: DType,
    role: &str,
    path: &str,
    line: usize,
) -> Result<(), Diagnostic> {
    let t = match expected {
        ValueType::Tensor(t) => t,
        other => {
            return Err(Diagnostic::new(
                "E_ONNX_CONTRACT",
                line,
                format!(
                    "manifest ONNX {} contract for '{}' must be a tensor, found {}",
                    role, path, other
                ),
            ))
        }
    };
    if t.dtype != actual_dtype {
        return Err(Diagnostic::new(
            "E_ONNX_CONTRACT",
            line,
            format!(
                "ONNX '{}' {} dtype mismatch: manifest declares {}, binary graph has {}",
                path, role, t.dtype, actual_dtype
            ),
        ));
    }
    let declared_shape: Vec<usize> = t
        .shape
        .iter()
        .map(|d| match d {
            Dim::Fixed(n) => Ok(*n),
            Dim::Sym(sym) => Err(Diagnostic::new(
                "E_ONNX_CONTRACT",
                line,
                format!(
                    "ONNX '{}' {} contract requires static dimensions, found symbolic '{}'",
                    path, role, sym
                ),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if declared_shape != actual_shape {
        return Err(Diagnostic::new(
            "E_ONNX_CONTRACT",
            line,
            format!(
                "ONNX '{}' {} shape mismatch: manifest declares {:?}, binary graph has {:?}",
                path, role, declared_shape, actual_shape
            ),
        ));
    }
    Ok(())
}

/// Cross-checks every `CapSpec::Onnx` capability referenced by `prog` against the inspected
/// ONNX binary metadata (dtype and static shape) before workspace code generation.
pub fn verify_onnx_contracts(
    prog: &Program,
    manifest: &HostManifest,
    provider: &dyn OnnxMetadataProvider,
) -> Result<Vec<String>, Diagnostic> {
    let mut onnx_paths = Vec::new();
    for u in &prog.uses {
        if let Some(CapSpec::Onnx {
            path,
            in_ty,
            out_ty,
            ..
        }) = manifest.caps.get(&u.manifest_name)
        {
            let meta = provider.inspect(path).map_err(|e| {
                Diagnostic::new(
                    "E_ONNX_INSPECT",
                    u.line,
                    format!("failed to inspect ONNX '{}': {}", path, e),
                )
            })?;
            check_tensor_against_onnx(in_ty, &meta.input_shape, meta.input_dtype, "input", path, u.line)?;
            check_tensor_against_onnx(
                out_ty,
                &meta.output_shape,
                meta.output_dtype,
                "output",
                path,
                u.line,
            )?;
            onnx_paths.push(path.clone());
        }
    }
    Ok(onnx_paths)
}

/// Compiles an ONNX model into Burn 0.22 Rust source (`models_dir/<stem>.rs`) and Burnpack
/// weights (`weights_dir/<stem>.bpk`) via `burn-onnx` `LoadStrategy::Bytes`.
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

/// Stub active when built without `--features onnx`.
#[cfg(not(feature = "onnx"))]
pub fn emit_burn_onnx_model(
    _onnx_path: &str,
    _models_dir: &Path,
    _weights_dir: &Path,
) -> Result<String, String> {
    Err("burn-onnx emission requires `--features onnx`".into())
}
