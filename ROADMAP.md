# Roadmap

## v0.1: Vision Vertical Slice (Completed)
- End-to-end static-shape ONNX image classification (`MobileNetV3-Small`) with `Pillow12Bilinear` across PyO3 0.30, C ABI, and Wasm SIMD.

## v0.2: Unified Verified Backend Over `pipeseal-zir` (Completed)
- Thin driver over tagged `pipeseal-zir`, eliminating duplicated frontend/checker/codegen/runtime code.
- Mandatory `--manifest <host.toml>` capability gating, explicit `sanitize(...)` runtime bounds enforcement, `#[repr(C)] u32` ABI, Kani symbolic proofs in `pipeseal-zir`, and 4 vision ops (`center_crop`, `pad`, `grayscale`, `swap_channels`).
- Live `onnx-ir` graph contract verification + `burn-onnx` 0.22 compilation + cross-target `pyo3,c,wasm` parity and ONNX Runtime benchmarks.

## v0.3: Multi-Photo Batching & Embeddings (Completed)
- Static fixed-batch `[N, C, H, W]` inference (`N > 1`) with compile-time shape proofs and Kani batch bounds, plus reusable-session heterogeneous `run_batch`.
- `@l2_norm` and finite-vector embedding sinks (`Vec<f32>`).

## v0.4: Video Frame Streams & Pre-Built Releases (Completed — Current, Over `pipeseal-zir` `v0.6.0`)
- Bounded `T`-frame ring-buffer `VideoStreamSession` (`NCTHW` / `NTCHW`) and deterministic frame sampling inside the `#![no_std]` verified core across Rust, PyO3 0.30, C ABI, and Wasm SIMD (host supplies raw decoded RGB/BGR frames; no video codecs in core).
- Automated multi-OS pure-Rust release binaries + `SHA256SUMS` (`v0.4.1`), backed by 19 Kani `0.68.0` proofs in `pipeseal-zir` `v0.6.0`.

## v0.5: Audio STFT & Versioned Mel-Spectrograms (Planned)
- Pure `#![no_std]` radix-2 FFT + versioned Mel profiles (`WhisperMel80`, `TorchaudioSlaney`) from raw mono PCM + explicit `sample_rate` checks (no audio codecs in core).

## Future
- `@nms` object detection, deterministic BPE/WordPiece tokenizers, opt-in Burn CubeCL GPU/WebGPU execution, and `Pillow13Bilinear` / `OpenCVLinear` profiles.
