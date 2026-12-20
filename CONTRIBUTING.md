# Contributing to pipeseal

`pipeseal` is a spec-first open-source compiler driver built over [`pipeseal-zir`](https://github.com/NolaGreek/pipeseal-zir). Before opening a pull request, read `RFC-0001.md` and `ROADMAP.md`.

## Where Changes Belong
- **Core IR, `.pipe` lowering, static checker, Kani proofs, and 4-target workspace codegen:** Live in [`pipeseal-zir`](https://github.com/NolaGreek/pipeseal-zir).
- **ONNX graph contract verification (`src/onnx_bridge.rs`), `burn-onnx` compilation, CLI driver (`src/cli.rs`), and live parity/benchmark harnesses (`scripts/`):** Live in this repository.

## Good First Contributions
1. **Add `OpenCVLinear` resize profile:** Implement a bit-exact `#![no_std]` `cv2.resize(..., INTER_LINEAR)` resampler in `pipeseal-zir` with a golden parity script against OpenCV.
2. **Add `Pillow13Bilinear` profile:** Match Pillow 13.0+'s vertical-first pass predicate from `Resample.c` under a separate versioned profile name.
3. **Support multi-model pipelines:** Extend workspace emission so pipelines calling two ONNX models accept a struct of named model byte slices instead of a single `model_bytes: &[u8]`.
4. **Add `cbindgen` header generation:** Emit a verified `bindings/c/include/pipeline.h` header during `pipeseal build`.

## Verification Rules
- Never weaken or bypass CI gates (no `|| true` on build or parity checks).
- Every new driver feature must ship with both positive and negative tests in `src/lib.rs` (passing under `RUSTFLAGS="-D warnings" cargo test` and `cargo test --features onnx`).
- Generated `out/core` workspaces must continue compiling cleanly under `RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release`.
