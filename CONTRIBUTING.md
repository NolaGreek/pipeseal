# Contributing to pipeseal

pipeseal is a spec-first open-source compiler project. Before opening a pull request, read `RFC-0001.md` and `ROADMAP.md`.

## Good First Contributions
1. **Add `OpenCVLinear` resize profile (v0.2):** Implement a bit-exact `#![no_std]` `cv2.resize(..., INTER_LINEAR)` resampler in `core/src/resize.rs` with a golden parity script against OpenCV.
2. **Add `Pillow13Bilinear` profile (v0.2):** Match Pillow 13.0+'s vertical-first pass predicate from `Resample.c` under a separate versioned profile name.
3. **Support multi-model pipelines:** Extend `core/src/lib.rs` emission so pipelines calling two ONNX models accept a struct of named model byte slices instead of a single `model_bytes: &[u8]`.
4. **Add `cbindgen` header generation:** Emit a verified `bindings/c/include/pipeline.h` header during `pipeseal build`.

## Verification Rules
- Never weaken or bypass CI gates (no `|| true` on build or parity checks).
- Every new primitive must ship with both positive type-check tests and negative compile-error diagnostic tests in `src/main.rs`.
- `out/core` must continue compiling cleanly under `cargo check --target wasm32-unknown-unknown --release`.
