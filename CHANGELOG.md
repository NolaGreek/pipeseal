# Changelog

All notable changes to `pipeseal` are documented in this file.

## [0.4.1] - 2026-12-20

Zero-core-code packaging and documentation patch release adding automated multi-OS pre-built binaries, `SHA256SUMS`, and updated docs. `src/` and the `pipeseal-zir` (`v0.6.0`) compiler backend remain untouched.

### Added
- **Pre-built multi-OS pure-Rust binaries + `SHA256SUMS` (`.github/workflows/release.yml`):** Automated release archives for Linux (`x86_64`), macOS (`aarch64` + cross-compiled `x86_64`), and Windows (`x86_64`), each bundling the standalone `pipeseal` binary (`default = []`, zero native C libraries), licenses, and `examples/`, verified by native allow/deny `--mock` smoke tests (`E_DOMAIN_MISMATCH`, `E_TAINT_LEAK`).
- **30-Second Quickstart (`README.md`) & `CHANGELOG.md`:** Binary download + `SHA256SUMS` verification, unsigned-binary notice, and explicit `cargo install --git https://github.com/NolaGreek/pipeseal --tag v0.4.1 --features onnx` instructions for live ONNX / Burn 0.22 compilation.

### Changed
- **`ROADMAP.md` & `CONTRIBUTING.md`:** Marked `v0.2`, `v0.3`, and `v0.4` completed (over `pipeseal-zir` `v0.6.0`) and updated contributor test/module pointers from `src/main.rs` to `src/lib.rs` and `pipeseal-zir`.

## [0.4.0] - 2026-12-17
- Upgraded backend dependency to `pipeseal-zir` `v0.6.0`, adding static `THWC` `[T, H, W, C]` rank-5 video pipelines (`NCTHW` / `NTCHW`) and bounded `T`-frame ring-buffer `StreamSession` support across Rust, PyO3 0.30, C ABI, and Wasm SIMD with live 5D `Conv3d` cross-target parity.

## [0.3.0] - 2026-12-16
- Added static fixed-batch (`N = 4`) inference, reusable-session heterogeneous `run_batch`, and `@l2_norm` finite-vector embedding pipelines with live cross-target parity.

## [0.2.0] - 2026-12-15
- Refactored `pipeseal` into a thin ONNX-bridge and 4-target build driver over the unified, zero-dependency `pipeseal-zir` compiler backend with mandatory `--manifest <host.toml>` capability gating and live `onnx-ir` + `burn-onnx` 0.22 compilation.

## [0.1.0] - 2026-12-12
- Initial vision vertical slice for static-shape `MobileNetV3-Small` classification (`Pillow12Bilinear`) across `#![no_std]` Rust, PyO3, C ABI, and Wasm SIMD.
