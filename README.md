# pipeseal
[![CI](https://github.com/NolaGreek/pipeseal/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NolaGreek/pipeseal/actions/workflows/ci.yml)

## Benchmarks

Latency measured on the same MobileNetV3-Small `480x640` RGB images (3 warmup runs, 20 timed runs on a GitHub Ubuntu runner). ONNX Runtime is currently faster on CPU; pipeseal trades some speed for a ~15x smaller Wasm binary, zero-skew preprocessing, and compile-time domain/layout checks.

| Runtime | Scope | Model Load (ms) | Median (ms/img) | P95 (ms/img) | Min (ms/img) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| pipeseal (PyO3 / Rust) | full pipeline (resize + norm + model + top5) | 18.97 | 20.67 | 20.94 | 20.53 |
| pipeseal (Native C ABI) | full pipeline (resize + norm + model + top5) | 15.45 | 21.23 | 22.01 | 20.95 |
| pipeseal (Wasm / Node.js) | full pipeline (1926.9 KB .wasm) | 54.75 | 30.22 | 39.19 | 30.05 |
| ONNX Runtime Python (1T) | full pipeline (Pillow + NumPy + ORT) | 22.90 | 5.12 | 5.16 | 5.09 |
| ONNX Runtime Python (default T) | full pipeline (Pillow + NumPy + ORT) | 18.37 | 5.25 | 5.43 | 5.19 |
| onnxruntime-web (Wasm 1T) | model only, no JS resize (28829.1 KB .wasm) | 340.51 | 12.26 | 13.88 | 11.90 |

A strict Python-syntax DSL that compiles an entire ML inference pipeline
(raw input -> preprocessing -> ONNX model -> postprocessing -> typed output)
into zero-skew Rust + Burn 0.22 artifacts.

The concrete problem this solves is training-serving skew in the glue around
the model: resizing, color-space layout, numeric scaling, normalization, and
output formatting. Teams either ship heavy Python containers or rewrite that
glue by hand in Rust, C++, or TypeScript and introduce silent mismatches.

pipeseal owns that seam. Training stays in PyTorch, JAX, or whatever framework
you already use. The compiler verifies shape, dtype, axis layout, color space,
and numeric domain at compile time, then emits three artifacts from one source
file:

- a Python extension (PyO3 0.30) for validation inside Python
- a native C ABI library for servers, mobile, and edge devices
- a WebAssembly + TypeScript package for browsers and Node.js

All three targets execute the exact same `#![no_std]` Rust core, making
cross-target drift a compile-time invariant rather than a production bug.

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
    return topk(probs, k=5, into=Prediction)
```

Omitting `scale_unit()` triggers a compile-time error before any Rust is emitted:

```text
error: domain mismatch in normalize(): expected (f32, Unit(0, 1)), found (u8, Range(0, 255))
  --> examples/mobilenet_broken_domain.pipe:14:12
   |
14 |     norm = normalize(
   |            ^
   = help: insert an explicit scale_unit() before normalize()
```

## v0.1 Scope and Non-Goals

| In Scope for v0.1 | Explicitly Cut (Hard Non-Goals) |
| :--- | :--- |
| Strict statically typed Python-syntax pipeline DSL | Dynamic typing, arbitrary Python runtime or `pip` imports |
| Compile-time checking of shape, dtype, layout, color, and numeric domain | General-purpose language features (classes, async I/O, networking) |
| Transpilation to `#![no_std]` Rust + Burn 0.22 (`burn-onnx`, `burn-flex`) | Custom LLVM/MLIR backend or custom GPU training kernels |
| Inference-only ONNX execution via `LoadStrategy::Bytes` | Training loops, automatic differentiation, optimizer state |
| Zero-skew targets for Python (PyO3), C ABI, and WebAssembly | Custom package manager, IDE/LSP, debugger, or standalone VM |

## Quickstart

```bash
rustc --version                                                   # requires >= 1.95
cargo test                                                        # 10 zero-dep compiler tests
cargo run -- inspect examples/mobilenet.pipe --mock               # view inferred types and SSA plan
cargo run -- build examples/mobilenet.pipe --out ./out --mock     # generate workspace
cd out/core && cargo check --target wasm32-unknown-unknown --release
```

To run with a real ONNX model, see `scripts/export_and_golden.py`, `scripts/verify_parity.py`, and `.github/workflows/ci.yml`.
