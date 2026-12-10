# Roadmap

## v0.1: Vision + Pillow12Bilinear (Current)
- End-to-end static-shape ONNX image classification (MobileNetV3-Small vertical slice).
- Compile-time verification of `(dtype, shape, layout, color, domain)` and SSA DAG move/clone planning.
- Bit-exact `#![no_std]` Rust port of Pillow < 13.0 bilinear resampling (`Pillow12Bilinear`).
- Zero-skew compilation to PyO3 0.30, native C ABI, and WebAssembly (`burn-flex` + `LoadStrategy::Bytes`).
- Hard-gated GitHub Actions CI verifying `< 1e-5` cross-target drift and PyTorch/Pillow golden parity.

## v0.2: Batched Inference, Additional Resize Profiles, and Text
- Static batch dimension tracking (`N > 1`) through type inference and runtime buffers.
- Versioned `Pillow13Bilinear` and `OpenCVLinear` resize profiles with bit-exact golden suites.
- Deterministic BPE and WordPiece tokenization primitives for text/embedding pipelines.

## v0.3: Hardware Device Selection and Audio
- Opt-in runtime `Device` selection (`CUDA`, `ROCm`, `Metal`, `Vulkan`, `WebGPU`) via Burn 0.22 CubeCL while keeping preprocessing on the verified deterministic CPU path.
- Streaming audio STFT preprocessing primitive for speech and acoustic pipelines.
