mod ast;
mod checker;
mod cli;
mod codegen;
mod codegen_bindings;
mod lexer;
mod onnx_bridge;
mod parser;

pub use ast::{Diagnostic, Program};
pub use checker::{CheckedPipeline, OnnxIoMeta, OnnxMetadataProvider, UsePlan};

pub fn compile_check(
    src: &str,
    onnx: &dyn OnnxMetadataProvider,
) -> Result<(Program, Vec<CheckedPipeline>), Vec<Diagnostic>> {
    let tokens = lexer::lex(src).map_err(|e| vec![e])?;
    let prog = parser::parse(tokens).map_err(|e| vec![e])?;
    let checked = checker::check_program(&prog, onnx)?;
    Ok((prog, checked))
}

fn main() {
    cli::run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::DType;
    use std::collections::HashMap;

    struct MockMobileNet;
    impl OnnxMetadataProvider for MockMobileNet {
        fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
            if path.ends_with("mobilenetv3_small.onnx") {
                Ok(OnnxIoMeta {
                    input_shape: vec![1, 3, 224, 224],
                    input_dtype: DType::F32,
                    output_shape: vec![1, 1000],
                    output_dtype: DType::F32,
                })
            } else {
                Err(format!("file not found: {}", path))
            }
        }
    }

    const VALID_SLICE: &str = r#"
struct Prediction:
    class_id: u32
    score: f32

model mobilenet_v3 = onnx("fixtures/mobilenetv3_small.onnx"):
    input:  Tensor[f32, [1, 3, 224, 224], layout=NCHW, color=RGB, domain=Normalized((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    output: Tensor[f32, [1, 1000], layout=NC, domain=Logits]

pipeline classify(
    img: Image[u8, [H, W, 3], layout=HWC, color=RGB, domain=Range(0, 255)]
) -> List[Prediction, 5]:
    resized = resize(img, height=224, width=224, profile=Pillow12Bilinear)
    unit = scale_unit(resized)
    norm = normalize(
        unit,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    chw = permute(norm, HWC -> CHW)
    batch = unsqueeze(chw, axis=0)
    logits = mobilenet_v3(batch)
    squeezed = squeeze(logits, axis=0)
    probs = softmax(squeezed, axis=0)
    return topk(probs, k=5, into=Prediction)
"#;

    #[test]
    fn valid_vertical_slice_passes() {
        let (_, checked) = compile_check(VALID_SLICE, &MockMobileNet).expect("valid slice should pass");
        assert_eq!(checked[0].use_plans.get("resized"), Some(&UsePlan::Move));
        assert_eq!(checked[0].use_plans.get("probs"), Some(&UsePlan::Move));
    }

    #[test]
    fn rejects_missing_scale_unit() {
        let bad = VALID_SLICE.replace("    unit = scale_unit(resized)\n", "").replace("        unit,", "        resized,");
        let rendered = compile_check(&bad, &MockMobileNet).unwrap_err()[0].render("pipeline.pipe", &bad);
        assert!(rendered.contains("domain mismatch in normalize()"));
        assert!(rendered.contains("scale_unit()"));
    }

    #[test]
    fn rejects_missing_permute_and_unsqueeze() {
        let bad = VALID_SLICE
            .replace("    chw = permute(norm, HWC -> CHW)\n", "")
            .replace("    batch = unsqueeze(chw, axis=0)\n", "")
            .replace("logits = mobilenet_v3(batch)", "logits = mobilenet_v3(norm)");
        let rendered = compile_check(&bad, &MockMobileNet).unwrap_err()[0].render("pipeline.pipe", &bad);
        assert!(rendered.contains("contract mismatch on model call 'mobilenet_v3'"));
        assert!(rendered.contains("permute(..., HWC -> CHW)"));
    }

    #[test]
    fn rejects_zero_std() {
        let bad = VALID_SLICE.replace("std=(0.229, 0.224, 0.225)", "std=(0.229, 0.0, 0.225)");
        assert!(compile_check(&bad, &MockMobileNet).unwrap_err()[0].message.contains("strictly greater than 0.0"));
    }

    #[test]
    fn rejects_resize_on_float_input() {
        let bad = VALID_SLICE.replace(
            "    resized = resize(img, height=224, width=224, profile=Pillow12Bilinear)\n    unit = scale_unit(resized)",
            "    unit0 = scale_unit(img)\n    unit = resize(unit0, height=224, width=224, profile=Pillow12Bilinear)",
        );
        assert!(compile_check(&bad, &MockMobileNet).unwrap_err()[0].message.contains("resize(Pillow12Bilinear) input violation"));
    }

    #[test]
    fn accepts_negative_norm_mean() {
        let neg = VALID_SLICE
            .replace("(0.485, 0.456, 0.406)", "(-0.5, -0.5, -0.5)")
            .replace("(0.229, 0.224, 0.225)", "(0.5, 0.5, 0.5)");
        compile_check(&neg, &MockMobileNet).expect("negative mean should parse and typecheck");
    }

    #[test]
    fn marks_clone_on_ssa_branch() {
        let branched = VALID_SLICE.replace(
            "    probs = softmax(squeezed, axis=0)\n    return topk(probs, k=5, into=Prediction)",
            "    probs_a = softmax(squeezed, axis=0)\n    probs_b = softmax(squeezed, axis=0)\n    return topk(probs_b, k=5, into=Prediction)",
        );
        let (_, checked) = compile_check(&branched, &MockMobileNet).expect("branched slice should pass");
        assert_eq!(checked[0].use_plans.get("squeezed"), Some(&UsePlan::Clone));
        assert_eq!(checked[0].use_plans.get("probs_a"), Some(&UsePlan::Unused));
        assert_eq!(checked[0].use_plans.get("probs_b"), Some(&UsePlan::Move));
    }

    #[test]
    fn codegen_emits_real_ast_values_and_no_clones_on_linear_slice() {
        let (prog, checked) = compile_check(VALID_SLICE, &MockMobileNet).expect("valid");
        let ws = codegen::emit_workspace(&prog, &checked[0], &HashMap::new()).expect("emit");
        let core = ws.files.get("core/src/lib.rs").unwrap();
        let core_cargo = ws.files.get("core/Cargo.toml").unwrap();
        let wasm_cargo = ws.files.get("bindings/wasm/Cargo.toml").unwrap();
        let rt = ws.files.get("core/src/runtime.rs").unwrap();
        let py_cargo = ws.files.get("bindings/python/Cargo.toml").unwrap();
        assert!(core.contains("#![no_std]"));
        assert!(core.contains("#![forbid(unsafe_code)]"));
        assert!(core_cargo.contains("\"flex\", \"simd\", \"store\""));
        assert!(wasm_cargo.contains("--enable-simd"));
        assert!(core.contains("pub mod resize;"));
        assert!(core.contains("pub struct ClassifySession"));
        assert!(core.contains("Device::flex()"));
        assert!(core.contains("0.485_f32"));
        assert!(core.contains("rt::topk(&probs, 5,"));
        assert!(!core.contains(".clone()"));
        assert!(rt.contains("libm::expf"));
        assert!(rt.contains("try_into_vec"));
        assert!(py_cargo.contains("pyo3 = { version = \"0.30\""));
    }

    #[test]
    fn codegen_emits_reusable_sessions_and_panic_safe_c_ffi() {
        let (prog, checked) = compile_check(VALID_SLICE, &MockMobileNet).expect("valid");
        let ws = codegen::emit_workspace(&prog, &checked[0], &HashMap::new()).expect("emit");
        let py = ws.files.get("bindings/python/src/lib.rs").unwrap();
        let wasm = ws.files.get("bindings/wasm/src/lib.rs").unwrap();
        let c = ws.files.get("bindings/c/src/lib.rs").unwrap();
        assert!(py.contains("#[pyclass(unsendable)]"));
        assert!(py.contains("struct ClassifySession"));
        assert!(wasm.contains("pub struct WasmClassifySession"));
        assert!(c.contains("catch_unwind"));
        assert!(c.contains("classify_session_create"));
        assert!(c.contains("classify_session_run"));
        assert!(c.contains("classify_session_free"));
    }

    #[test]
    fn codegen_wires_real_burn_onnx_module_when_stems_provided() {
        let (prog, checked) = compile_check(VALID_SLICE, &MockMobileNet).expect("valid");
        let mut stems = HashMap::new();
        stems.insert("mobilenet_v3".into(), "mobilenetv3_small".into());
        let ws = codegen::emit_workspace(&prog, &checked[0], &stems).expect("emit");
        let core = ws.files.get("core/src/lib.rs").unwrap();
        assert!(core.contains("pub mod models;"));
        assert!(core.contains("models::mobilenetv3_small::Model::from_bytes(bytes, &device);"));
        assert!(!core.contains("pub struct MobilenetV3Model"));
    }

    #[test]
    fn codegen_emits_clone_then_move_on_branched_ssa() {
        let branched = VALID_SLICE.replace(
            "    probs = softmax(squeezed, axis=0)\n    return topk(probs, k=5, into=Prediction)",
            "    probs_a = softmax(squeezed, axis=0)\n    probs_b = softmax(squeezed, axis=0)\n    return topk(probs_b, k=5, into=Prediction)",
        );
        let (prog, checked) = compile_check(&branched, &MockMobileNet).expect("branched");
        let ws = codegen::emit_workspace(&prog, &checked[0], &HashMap::new()).expect("emit");
        let core = ws.files.get("core/src/lib.rs").unwrap();
        assert!(core.contains("let _probs_a = rt::softmax(squeezed.clone(), 0)?;"));
        assert!(core.contains("let probs_b = rt::softmax(squeezed, 0)?;"));
    }
}
