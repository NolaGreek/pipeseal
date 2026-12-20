# pipeseal

[![CI](https://github.com/NolaGreek/pipeseal/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal/actions/workflows/ci.yml)

Thin ONNX-bridge (`onnx-ir` + `burn-onnx` 0.22), 4-target build driver, and live cross-target parity/benchmark harness over the verified **[`pipeseal-zir`](https://github.com/NolaGreek/pipeseal-zir)** (`v0.6.0`) compiler backend (`#![forbid(unsafe_code)]`).

> **Ecosystem Overview**
> - **[`pipeseal`](https://github.com/NolaGreek/pipeseal) (`v0.4.1`):** User-facing Python-syntax DSL for ML inference pipelines (compiles via `pipeseal-zir`).
> - **[`pipeseal-zir`](https://github.com/NolaGreek/pipeseal-zir) (`v0.6.0`):** Zero-dependency Rust SSA compiler, static verifier, Kani-proved core, and 4-target code generator powering `pipeseal`.
> - **[`zir-agent`](https://github.com/NolaGreek/zir-agent) (`v1.3.0`):** Independent, standalone AI-agent 2-axis IFC security gate, 3-lock `SessionState`, and MCP policy proxy built with the same formal-verification approach.

## Architecture (v0.4.0 — Unified Backend)

As of **`v0.4.0`**, `pipeseal` delegates all `.pipe` parsing, lowering to `.zir`, static `(dtype, shape, layout, color, domain)` checking, capability-manifest gating, taint tracking, Kani-verified kernel invariants, and deterministic `#![no_std]` Rust/PyO3/C/Wasm workspace generation directly to **`pipeseal-zir` (`tag = "v0.6.0"`)**.

`pipeseal` owns the ONNX compilation and live deployment seam:
* **ONNX Binary Contract Verification (`src/onnx_bridge.rs`):** Cross-checks every referenced `CapSpec::Onnx` manifest contract against the actual `.onnx` graph's static input/output shapes and dtypes via `onnx-ir` 0.22 before emitting code.
* **Real Burn 0.22 Model & Burnpack Weight Compilation (`--features onnx`):** Compiles `.onnx` models via `burn-onnx` (`LoadStrategy::Bytes`) and wires them into the unified 4-target workspace (`core` `#![no_std]` + PyO3 0.30 + C ABI with `catch_unwind` + `wasm-bindgen` SIMD).
* **Live Cross-Target Parity & ONNX Runtime Benchmarks (`scripts/verify_parity.py`, `scripts/benchmark.py`):** Verifies `< 1e-5` cross-target drift across PyO3, C ABI, and Wasm, `< 1e-4` PyTorch golden parity, and measures end-to-end latency against ONNX Runtime CPU and `onnxruntime-web`.

## Vertical Slice Example

```python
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
    top5 = topk(probs, k=5, into=Prediction)
    clean = sanitize(top5, policy="topk_bounds(k=5,classes=1000)")
    return clean
```

Every build requires an explicit host-owned `--manifest <host.toml>` (default-deny). Omitting `scale_unit()` fails with `E_DOMAIN_MISMATCH`, and omitting `sanitize(...)` against a `require_taint = "Clean"` sink fails honestly with `E_TAINT_LEAK`.

## 30-Second Quickstart (Pre-Built Binaries)

Download a pre-built archive for Linux (`x86_64`), macOS (`aarch64` / `x86_64`), or Windows (`x86_64`) from [GitHub Releases](https://github.com/NolaGreek/pipeseal/releases/latest) along with `SHA256SUMS`. Each archive bundles the standalone pure-Rust `pipeseal` CLI, licenses, and `examples/` so you can verify, inspect, and emit 4-target workspaces (`--mock`) immediately without cloning the repo or installing Rust:

```bash
# Example: Linux x86_64 (swap target for aarch64-apple-darwin or x86_64-apple-darwin)
curl -fsSLO https://github.com/NolaGreek/pipeseal/releases/download/v0.4.1/pipeseal-v0.4.1-x86_64-unknown-linux-gnu.tar.gz
curl -fsSLO https://github.com/NolaGreek/pipeseal/releases/download/v0.4.1/SHA256SUMS
sha256sum --ignore-missing -c SHA256SUMS   # on macOS: grep aarch64-apple-darwin SHA256SUMS | shasum -a 256 -c -
tar -xzf pipeseal-v0.4.1-x86_64-unknown-linux-gnu.tar.gz

# Verify valid pipelines and confirm domain/taint violations fail closed (exit 1)
./pipeseal check examples/mobilenet.pipe --manifest examples/host.toml --mock
./pipeseal inspect examples/video_cnn3d.pipe --manifest examples/video_host.toml --mock
./pipeseal check examples/mobilenet_broken_domain.pipe --manifest examples/host.toml --mock   # E_DOMAIN_MISMATCH
./pipeseal check examples/mobilenet_unsanitized.pipe --manifest examples/host.toml --mock     # E_TAINT_LEAK
./pipeseal build examples/mobilenet.pipe --manifest examples/host.toml --out ./out --mock
```

> **Unsigned binary notice & live ONNX compilation (`--features onnx`):** Pre-built release binaries are pure-Rust default builds (`default = []`, zero native C libraries) and are currently unsigned, so macOS Gatekeeper or Windows SmartScreen may prompt on first launch. For live `.onnx` graph inspection (`onnx-ir`) and Burn 0.22 weight compilation (`burn-onnx`), install from source with Rust >= 1.95:
>
> ```bash
> cargo install --git https://github.com/NolaGreek/pipeseal --tag v0.4.1 --features onnx
> ```

## Building & Testing From Source

```bash
rustc --version                                                                                      # requires >= 1.95
RUSTFLAGS="-D warnings" cargo test                                                                   # 13 unit tests + 1 doctest
cargo run -- inspect examples/mobilenet.pipe --manifest examples/host.toml --mock                    # inspect verified SSA trace
cargo run -- build examples/mobilenet.pipe --manifest examples/host.toml --out ./out --mock          # emit 4-target workspace
(cd out/core && RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --release)
```

To run live `burn-onnx` compilation, cross-target PyO3/C/Wasm parity, and head-to-head ONNX Runtime benchmarks, see `scripts/export_and_golden.py`, `scripts/verify_parity.py`, `scripts/benchmark.py`, and `.github/workflows/ci.yml`.
