//! Thin ONNX-bridge and 4-target build driver over the verified `pipeseal-zir` backend.
//!
//! All `.pipe` lowering, static `(dtype, shape, layout, color, domain)` checking, capability
//! gating, taint tracking, and deterministic `#![no_std]` Burn 0.22 + PyO3 0.30 + C ABI +
//! `wasm-bindgen` SIMD code generation live in `pipeseal-zir` (`v0.6.0`). `pipeseal` adds
//! live `onnx-ir` graph contract cross-verification and `burn-onnx` model/weight compilation.
//!
//! # Quick Start
//!
//! ```
//! use pipeseal::{verify_and_check_onnx, MockOnnxProvider};
//!
//! let manifest = r#"
//! [caps."cap.input.rgb_u8"]
//! kind = "input"
//! type = "u8[H,W,3]:HWC:RGB:U255"
//! taint = "Tainted"
//! max_uses = 1
//!
//! [caps."cap.onnx.mobilenet_v3"]
//! kind = "onnx"
//! path = "fixtures/mobilenetv3_small.onnx"
//! input = "f32[1,3,224,224]:NCHW:RGB:Norm(0.485,0.456,0.406|0.229,0.224,0.225)"
//! output = "f32[1,1000]:NC:Logits"
//! max_uses = 1
//!
//! [caps."cap.sink.top5_clean"]
//! kind = "sink"
//! type = "List[Prediction,5]"
//! require_taint = "Clean"
//! allowed_sanitizers = ["topk_bounds(k=5,classes=1000)"]
//! max_uses = 1
//! "#;
//!
//! let pipe = r#"
//! struct Prediction:
//!     class_id: u32
//!     score: f32
//!
//! model mobilenet_v3 = onnx("fixtures/mobilenetv3_small.onnx"):
//!     input:  Tensor[f32, [1, 3, 224, 224], layout=NCHW, color=RGB, domain=Normalized((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
//!     output: Tensor[f32, [1, 1000], layout=NC, domain=Logits]
//!
//! pipeline classify(
//!     img: Image[u8, [H, W, 3], layout=HWC, color=RGB, domain=Range(0, 255)]
//! ) -> List[Prediction, 5]:
//!     resized = resize(img, height=224, width=224, profile=Pillow12Bilinear)
//!     unit = scale_unit(resized)
//!     norm = normalize(unit, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
//!     chw = permute(norm, HWC -> CHW)
//!     batch = unsqueeze(chw, axis=0)
//!     logits = mobilenet_v3(batch)
//!     squeezed = squeeze(logits, axis=0)
//!     probs = softmax(squeezed, axis=0)
//!     top5 = topk(probs, k=5, into=Prediction)
//!     clean = sanitize(top5, policy="topk_bounds(k=5,classes=1000)")
//!     return clean
//! "#;
//!
//! let report = verify_and_check_onnx(pipe, manifest, true, &MockOnnxProvider).unwrap();
//! assert_eq!(report.checked.steps.len(), 12);
//! assert_eq!(report.onnx_paths, vec!["fixtures/mobilenetv3_small.onnx"]);
//! ```

#![forbid(unsafe_code)]

pub mod cli;
pub mod onnx_bridge;

pub use onnx_bridge::{
    emit_burn_onnx_model, verify_onnx_contracts, MockOnnxProvider, OnnxIoMeta, OnnxIrProvider,
    OnnxMetadataProvider,
};
pub use pipeseal_zir::{
    check_program, emit_workspace, format_ir_program, lower_pipe_to_ir, parse_ir, parse_manifest,
    CheckedProgram, Diagnostic, Workspace,
};

/// Result of full `pipeseal-zir` static verification plus ONNX binary contract inspection.
#[derive(Debug, Clone)]
pub struct VerificationReport {
    pub checked: CheckedProgram,
    pub onnx_paths: Vec<String>,
    pub inferred_pipeline_name: String,
}

/// Verifies `.pipe` (`is_pipe == true`) or `.zir` (`is_pipe == false`) against a host manifest
/// using `pipeseal-zir`'s single verifier, then cross-checks all referenced ONNX models via
/// `provider`.
pub fn verify_and_check_onnx(
    src: &str,
    manifest_src: &str,
    is_pipe: bool,
    provider: &dyn OnnxMetadataProvider,
) -> Result<VerificationReport, Diagnostic> {
    let manifest = parse_manifest(manifest_src)?;
    let (prog, inferred_name) = if is_pipe {
        let (p, meta) = lower_pipe_to_ir(src, &manifest)?;
        (p, meta.pipeline_name)
    } else {
        (parse_ir(src)?, "classify".to_string())
    };
    let checked = check_program(&prog, &manifest)?;
    let onnx_paths = verify_onnx_contracts(&prog, &manifest, provider)?;
    Ok(VerificationReport {
        checked,
        onnx_paths,
        inferred_pipeline_name: inferred_name,
    })
}

/// Lowers `.pipe` into canonical `.zir` text after full verification and ONNX contract checks.
pub fn lower_and_check(
    pipe_src: &str,
    manifest_src: &str,
    provider: &dyn OnnxMetadataProvider,
) -> Result<String, Diagnostic> {
    let manifest = parse_manifest(manifest_src)?;
    let (prog, _) = lower_pipe_to_ir(pipe_src, &manifest)?;
    let _checked = check_program(&prog, &manifest)?;
    let _paths = verify_onnx_contracts(&prog, &manifest, provider)?;
    Ok(format_ir_program(&prog))
}

/// Verifies `.pipe` or `.zir` + ONNX contracts and emits the unified 4-target workspace
/// (`core` `#![no_std]` Burn 0.22 + `bindings/{python,wasm,c}`).
pub fn build_workspace_files(
    src: &str,
    manifest_src: &str,
    is_pipe: bool,
    pipeline_name_override: Option<&str>,
    model_stem: Option<&str>,
    provider: &dyn OnnxMetadataProvider,
) -> Result<Workspace, Diagnostic> {
    let manifest = parse_manifest(manifest_src)?;
    let (prog, inferred_name) = if is_pipe {
        let (p, meta) = lower_pipe_to_ir(src, &manifest)?;
        (p, meta.pipeline_name)
    } else {
        (parse_ir(src)?, "classify".to_string())
    };
    let checked = check_program(&prog, &manifest)?;
    let _paths = verify_onnx_contracts(&prog, &manifest, provider)?;
    let pipe_name = pipeline_name_override.unwrap_or(&inferred_name);
    emit_workspace(&prog, &manifest, &checked, pipe_name, model_stem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pipeseal_zir::DType;

    const HOST_MANIFEST: &str = include_str!("../examples/host.toml");
    const MOBILENET_PIPE: &str = include_str!("../examples/mobilenet.pipe");
    const BROKEN_DOMAIN_PIPE: &str = include_str!("../examples/mobilenet_broken_domain.pipe");
    const UNSANITIZED_PIPE: &str = include_str!("../examples/mobilenet_unsanitized.pipe");
    const VISION_MANIFEST: &str = include_str!("../examples/vision_host.toml");
    const VISION_BGR_PIPE: &str = include_str!("../examples/vision_bgr_crop_pad.pipe");

    struct WrongShapeProvider;
    impl OnnxMetadataProvider for WrongShapeProvider {
        fn inspect(&self, _path: &str) -> Result<OnnxIoMeta, String> {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 3, 299, 299],
                input_dtype: DType::F32,
                output_shape: vec![1, 1000],
                output_dtype: DType::F32,
            })
        }
    }

    struct WrongDTypeProvider;
    impl OnnxMetadataProvider for WrongDTypeProvider {
        fn inspect(&self, _path: &str) -> Result<OnnxIoMeta, String> {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 3, 224, 224],
                input_dtype: DType::U8,
                output_shape: vec![1, 1000],
                output_dtype: DType::F32,
            })
        }
    }

    #[test]
    fn valid_mobilenet_pipe_verifies_and_builds_4_target_workspace() {
        let report =
            verify_and_check_onnx(MOBILENET_PIPE, HOST_MANIFEST, true, &MockOnnxProvider).unwrap();
        assert_eq!(report.checked.steps.len(), 12);
        assert_eq!(report.inferred_pipeline_name, "classify");
        assert_eq!(report.onnx_paths, vec!["fixtures/mobilenetv3_small.onnx"]);

        let ws = build_workspace_files(
            MOBILENET_PIPE,
            HOST_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        assert_eq!(ws.files.len(), 12);

        let core_lib = &ws.files["core/src/lib.rs"];
        let core_rt = &ws.files["core/src/rt.rs"];
        let core_gen = &ws.files["core/src/generated.rs"];
        let py = &ws.files["bindings/python/src/lib.rs"];
        let wasm = &ws.files["bindings/wasm/src/lib.rs"];
        let c = &ws.files["bindings/c/src/lib.rs"];

        assert!(core_lib.contains("#![no_std]"));
        assert!(core_lib.contains("#![forbid(unsafe_code)]"));
        assert!(core_lib.contains("pub type ClassifySession = ZirPipeline;"));
        assert!(core_rt.contains("#[repr(C)]"));
        assert!(core_rt.contains("pub class_id: u32,"));
        assert!(core_gen.contains("rt::sanitize_topk_bounds(r_9, 5, 1000)?"));
        assert!(!core_gen.contains(".clone()"));
        assert!(py.contains("struct ClassifySession"));
        assert!(wasm.contains("pub struct WasmClassifySession"));
        assert!(c.contains("classify_session_create"));
        assert!(c.contains("catch_unwind"));
    }

    #[test]
    fn real_burn_onnx_model_stem_wires_models_module_cleanly() {
        let ws = build_workspace_files(
            MOBILENET_PIPE,
            HOST_MANIFEST,
            true,
            None,
            Some("mobilenetv3_small"),
            &MockOnnxProvider,
        )
        .unwrap();
        assert!(ws.files["core/src/lib.rs"].contains("#[allow(warnings)]\npub mod models;"));
        assert!(ws.files["core/src/model.rs"].contains("crate::models::mobilenetv3_small::Model"));
    }

    #[test]
    fn rejects_broken_domain_pipe_via_pipeseal_zir_checker() {
        let err =
            verify_and_check_onnx(BROKEN_DOMAIN_PIPE, HOST_MANIFEST, true, &MockOnnxProvider)
                .unwrap_err();
        assert_eq!(err.code, "E_DOMAIN_MISMATCH");
    }

    #[test]
    fn rejects_unsanitized_pipe_honestly_with_taint_leak() {
        let err =
            verify_and_check_onnx(UNSANITIZED_PIPE, HOST_MANIFEST, true, &MockOnnxProvider)
                .unwrap_err();
        assert_eq!(err.code, "E_TAINT_LEAK");
    }

    #[test]
    fn rejects_onnx_binary_shape_and_dtype_mismatch() {
        let err_shape =
            verify_and_check_onnx(MOBILENET_PIPE, HOST_MANIFEST, true, &WrongShapeProvider)
                .unwrap_err();
        assert_eq!(err_shape.code, "E_ONNX_CONTRACT");
        assert!(err_shape.message.contains("shape mismatch"));

        let err_dtype =
            verify_and_check_onnx(MOBILENET_PIPE, HOST_MANIFEST, true, &WrongDTypeProvider)
                .unwrap_err();
        assert_eq!(err_dtype.code, "E_ONNX_CONTRACT");
        assert!(err_dtype.message.contains("dtype mismatch"));
    }

    #[test]
    fn inherits_v041_vision_ops_and_symbolic_pad_tracking_from_pipeseal_zir() {
        let ws = build_workspace_files(
            VISION_BGR_PIPE,
            VISION_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        assert!(gen.contains("rt::swap_channels_hwc_u8(&r_0, height, width)?"));
        assert!(gen.contains("rt::pad_hwc_u8(&r_1, height, width, 3, 4, 4, 8, 8, 0)?"));
        assert!(gen.contains(
            "rt::resize_pil12_rgb(&r_2, rt::checked_add_dim(height, 8)?, rt::checked_add_dim(width, 16)?, 256, 256)?"
        ));
        assert!(gen.contains("rt::center_crop_hwc_u8(&r_3, 256, 256, 3, 224, 224)?"));
    }

    #[test]
    fn lowered_zir_roundtrips_through_pipeseal_driver_directly() {
        let zir = lower_and_check(MOBILENET_PIPE, HOST_MANIFEST, &MockOnnxProvider).unwrap();
        let report_zir =
            verify_and_check_onnx(&zir, HOST_MANIFEST, false, &MockOnnxProvider).unwrap();
        assert_eq!(report_zir.checked.steps.len(), 12);

        let ws_pipe = build_workspace_files(
            MOBILENET_PIPE,
            HOST_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        let ws_zir = build_workspace_files(
            &zir,
            HOST_MANIFEST,
            false,
            Some("classify"),
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        assert_eq!(
            ws_pipe.files["core/src/generated.rs"],
            ws_zir.files["core/src/generated.rs"]
        );
    }

    const BATCH4_MANIFEST: &str = include_str!("../examples/batch4_host.toml");
    const BATCH4_PIPE: &str = include_str!("../examples/mobilenet_batch4.pipe");
    const EMBED_MANIFEST: &str = include_str!("../examples/embed_host.toml");
    const EMBED_PIPE: &str = include_str!("../examples/mobilenet_embed.pipe");

    #[test]
    fn static_batch4_pipe_verifies_onnx_contract_and_emits_4_target_workspace() {
        let report =
            verify_and_check_onnx(BATCH4_PIPE, BATCH4_MANIFEST, true, &MockOnnxProvider).unwrap();
        assert_eq!(report.inferred_pipeline_name, "classify_batch4");
        assert_eq!(report.onnx_paths, vec!["fixtures/mobilenetv3_small_b4.onnx"]);

        let ws = build_workspace_files(
            BATCH4_PIPE,
            BATCH4_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        assert!(gen.contains("pub const BATCH_SIZE: usize = 4;"));
        assert!(gen.contains("rt::sanitize_topk_bounds_batch(r_7, 4, 5, 1000)?"));
        assert!(!gen.contains("pub fn run_batch("));
    }

    #[test]
    fn single_image_workspace_exposes_heterogeneous_run_batch_across_targets() {
        let ws = build_workspace_files(
            MOBILENET_PIPE,
            HOST_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        assert!(ws.files["core/src/generated.rs"].contains("pub fn run_batch("));
        assert!(ws.files["bindings/python/src/lib.rs"].contains("fn run_batch("));
        assert!(ws.files["bindings/wasm/src/lib.rs"].contains("pub fn run_batch("));
        assert!(ws.files["bindings/c/src/lib.rs"].contains("classify_session_run_batch"));
    }

    #[test]
    fn embedding_pipe_verifies_and_emits_f32_target_bindings() {
        let ws = build_workspace_files(
            EMBED_PIPE,
            EMBED_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        assert!(ws.files["core/src/generated.rs"].contains("rt::l2_norm_1d(&r_7)?"));
        assert!(ws.files["core/src/generated.rs"].contains("rt::sanitize_finite_vec(r_8, 1000)?"));
        assert!(ws.files["bindings/python/src/lib.rs"].contains("-> PyResult<Vec<f32>>"));
        assert!(ws.files["bindings/wasm/src/lib.rs"].contains("-> Result<Vec<f32>, JsValue>"));
        assert!(ws.files["bindings/c/src/lib.rs"].contains("out_buf: *mut f32"));
    }

    const VIDEO_MANIFEST: &str = include_str!("../examples/video_host.toml");
    const VIDEO_PIPE: &str = include_str!("../examples/video_cnn3d.pipe");
    const VIDEO_EMBED_MANIFEST: &str = include_str!("../examples/video_embed_host.toml");
    const VIDEO_EMBED_PIPE: &str = include_str!("../examples/video_embed.pipe");

    #[test]
    fn video_cnn3d_pipe_verifies_rank5_onnx_contract_and_emits_stream_workspace() {
        let report =
            verify_and_check_onnx(VIDEO_PIPE, VIDEO_MANIFEST, true, &MockOnnxProvider).unwrap();
        assert_eq!(report.inferred_pipeline_name, "classify_video");
        assert_eq!(report.onnx_paths, vec!["fixtures/video_cnn3d.onnx"]);

        let ws = build_workspace_files(
            VIDEO_PIPE,
            VIDEO_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        assert!(gen.contains("pub const CLIP_FRAMES: usize = 4;"));
        assert!(gen.contains("Tensor::<5>::from_data(TensorData::new(r_4, [1, 3, 4, 32, 32]), &self.device)"));
        assert!(gen.contains("pub struct ZirVideoStream"));
        assert!(ws.files["bindings/python/src/lib.rs"].contains("struct ClassifyVideoStreamSession"));
        assert!(ws.files["bindings/wasm/src/lib.rs"].contains("pub struct WasmClassifyVideoStreamSession"));
        assert!(ws.files["bindings/c/src/lib.rs"].contains("classify_video_stream_push_frame"));
    }

    #[test]
    fn video_embed_pipe_with_sample_frames_emits_f32_stream_workspace() {
        let ws = build_workspace_files(
            VIDEO_EMBED_PIPE,
            VIDEO_EMBED_MANIFEST,
            true,
            None,
            None,
            &MockOnnxProvider,
        )
        .unwrap();
        let gen = &ws.files["core/src/generated.rs"];
        assert!(gen.contains("rt::sample_frames_thwc_u8(&r_0, 8, 4, height, width, 3)?"));
        assert!(gen.contains("rt::l2_norm_1d(&r_8)?"));
        assert!(gen.contains("rt::sanitize_finite_vec(r_9, 10)?"));
        assert!(ws.files["bindings/python/src/lib.rs"].contains("-> PyResult<Option<Vec<f32>>>"));
        assert!(ws.files["bindings/wasm/src/lib.rs"].contains("pub struct WasmEmbedVideoStreamSession"));
        assert!(ws.files["bindings/c/src/lib.rs"].contains("embed_video_stream_push_frame"));
        assert!(ws.files["bindings/c/src/lib.rs"].contains("out_buf: *mut f32"));
    }

    #[test]
    fn rejects_rank5_video_onnx_shape_mismatch() {
        let bad_manifest = VIDEO_MANIFEST.replace("f32[1,3,4,32,32]", "f32[1,3,8,32,32]");
        let bad_pipe = VIDEO_PIPE
            .replace("[1, 3, 4, 32, 32]", "[1, 3, 8, 32, 32]")
            .replace("[4, H, W, 3]", "[8, H, W, 3]");
        let bad_manifest = bad_manifest.replace("u8[4,H,W,3]", "u8[8,H,W,3]");
        let err =
            verify_and_check_onnx(&bad_pipe, &bad_manifest, true, &MockOnnxProvider).unwrap_err();
        assert_eq!(err.code, "E_ONNX_CONTRACT");
    }
}
