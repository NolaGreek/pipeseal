#!/usr/bin/env python3
"""Head-to-head latency and binary footprint benchmark:
pipeseal (PyO3, C ABI, Wasm) vs ONNX Runtime (Python CPU & onnxruntime-web Wasm).
Measures model load time and steady-state per-image latency separately on the
exact same 480x640 RGB MobileNetV3-Small input image.
"""
import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

FIXTURES = Path("fixtures")
GOLDEN = json.loads((FIXTURES / "golden.json").read_text())
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CPrediction(ctypes.Structure):
    _fields_ = [("class_id", ctypes.c_uint32), ("score", ctypes.c_float)]


def summarize(samples_ms):
    s = sorted(samples_ms)
    p95_idx = min(len(s) - 1, max(0, int(0.95 * len(s)) - 1))
    return {
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[p95_idx], 2),
        "min_ms": round(s[0], 2),
    }


def bench_pipeseal_pyo3(raw: bytes, h: int, w: int, bpk: bytes, warmup: int, iters: int):
    import pipeline

    t0 = time.perf_counter()
    sess = pipeline.ClassifySession(bpk)
    load_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup):
        sess.run(raw, h, w)

    times = []
    for _ in range(iters):
        t = time.perf_counter()
        sess.run(raw, h, w)
        times.append((time.perf_counter() - t) * 1000.0)

    return {
        "name": "pipeseal (PyO3 / Rust)",
        "scope": "full pipeline (resize + norm + model + top5)",
        "load_ms": round(load_ms, 2),
        **summarize(times),
    }


def bench_pipeseal_c(out_dir: Path, raw: bytes, h: int, w: int, bpk: bytes, warmup: int, iters: int):
    ext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
    prefix = "" if platform.system() == "Windows" else "lib"
    lib_path = out_dir / "target" / "release" / f"{prefix}pipeline_c{ext}"
    lib = ctypes.CDLL(str(lib_path))
    u8p = ctypes.POINTER(ctypes.c_uint8)

    lib.classify_session_create.argtypes = [u8p, ctypes.c_size_t]
    lib.classify_session_create.restype = ctypes.c_void_p
    lib.classify_session_run.argtypes = [
        ctypes.c_void_p, u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(CPrediction), ctypes.c_size_t,
    ]
    lib.classify_session_run.restype = ctypes.c_ssize_t
    lib.classify_session_free.argtypes = [ctypes.c_void_p]
    lib.classify_session_free.restype = None

    bpk_buf = (ctypes.c_uint8 * len(bpk)).from_buffer_copy(bpk)
    px_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    out_buf = (CPrediction * 5)()

    t0 = time.perf_counter()
    handle = lib.classify_session_create(bpk_buf, len(bpk))
    load_ms = (time.perf_counter() - t0) * 1000.0
    assert handle, "classify_session_create returned NULL"

    try:
        for _ in range(warmup):
            n = lib.classify_session_run(handle, px_buf, len(raw), h, w, out_buf, 5)
            assert n == 5, f"classify_session_run failed: {n}"
        times = []
        for _ in range(iters):
            t = time.perf_counter()
            n = lib.classify_session_run(handle, px_buf, len(raw), h, w, out_buf, 5)
            times.append((time.perf_counter() - t) * 1000.0)
            assert n == 5
    finally:
        lib.classify_session_free(handle)

    return {
        "name": "pipeseal (Native C ABI)",
        "scope": "full pipeline (resize + norm + model + top5)",
        "load_ms": round(load_ms, 2),
        **summarize(times),
    }


def bench_pipeseal_wasm(pkg_dir: Path, raw_path: Path, h: int, w: int, bpk_path: Path, warmup: int, iters: int):
    js = """
const fs = require('fs');
const { performance } = require('perf_hooks');
const m = require(process.argv[1]);
const px = fs.readFileSync(process.argv[2]);
const h = Number(process.argv[3]);
const w = Number(process.argv[4]);
const bpk = fs.readFileSync(process.argv[5]);
const warmup = Number(process.argv[6]);
const iters = Number(process.argv[7]);

const t0 = performance.now();
const sess = new m.WasmClassifySession(bpk);
const load_ms = performance.now() - t0;

for (let i = 0; i < warmup; i++) {
  const res = sess.run(px, h, w);
  res.forEach(p => p.free());
}
const times = [];
for (let i = 0; i < iters; i++) {
  const t = performance.now();
  const res = sess.run(px, h, w);
  times.push(performance.now() - t);
  res.forEach(p => p.free());
}
sess.free();
console.log(JSON.stringify({ load_ms, times }));
"""
    proc = subprocess.run(
        ["node", "-e", js, str(pkg_dir.resolve()), str(raw_path), str(h), str(w), str(bpk_path), str(warmup), str(iters)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    wasm_kb = round((pkg_dir / "pipeline_wasm_bg.wasm").stat().st_size / 1024, 1)
    return {
        "name": "pipeseal (Wasm / Node.js)",
        "scope": f"full pipeline ({wasm_kb} KB .wasm)",
        "load_ms": round(data["load_ms"], 2),
        **summarize(data["times"]),
    }


def bench_ort_python(onnx_path: Path, raw: bytes, h: int, w: int, threads: int, warmup: int, iters: int):
    import onnxruntime as ort

    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    in_name = sess.get_inputs()[0].name

    def run_once():
        resized = np.asarray(
            Image.fromarray(arr, mode="RGB").resize((224, 224), resample=Image.Resampling.BILINEAR, reducing_gap=None)
        )
        nchw = np.transpose((resized.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))[None, ...]
        logits = sess.run(None, {in_name: nchw})[0][0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        _ = np.argsort(-probs)[:5]

    for _ in range(warmup):
        run_once()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        run_once()
        times.append((time.perf_counter() - t) * 1000.0)

    label = f"ONNX Runtime Python ({threads}T)" if threads > 0 else "ONNX Runtime Python (default T)"
    return {
        "name": label,
        "scope": "full pipeline (Pillow + NumPy + ORT)",
        "load_ms": round(load_ms, 2),
        **summarize(times),
    }


def bench_ort_web_wasm(onnx_path: Path, raw: bytes, h: int, w: int, warmup: int, iters: int):
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    resized = np.asarray(
        Image.fromarray(arr, mode="RGB").resize((224, 224), resample=Image.Resampling.BILINEAR, reducing_gap=None)
    )
    nchw = np.transpose((resized.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))[None, ...].astype(np.float32)
    tmp_tensor = FIXTURES / "_bench_nchw.f32"
    tmp_tensor.write_bytes(nchw.tobytes())

    js = """
const fs = require('fs');
const path = require('path');
const { performance } = require('perf_hooks');
const ort = require('onnxruntime-web');

(async () => {
  ort.env.wasm.numThreads = 1;
  const modelBytes = fs.readFileSync(process.argv[1]);
  const f32Buf = fs.readFileSync(process.argv[2]);
  const inputData = new Float32Array(f32Buf.buffer, f32Buf.byteOffset, f32Buf.byteLength / 4);
  const warmup = Number(process.argv[3]);
  const iters = Number(process.argv[4]);

  const distDir = path.dirname(require.resolve('onnxruntime-web'));
  const wasmFiles = fs.readdirSync(distDir).filter(f => f.endsWith('.wasm'));
  const wasmSizesKb = Object.fromEntries(
    wasmFiles.map(f => [f, Math.round((fs.statSync(path.join(distDir, f)).size / 1024) * 10) / 10])
  );

  const t0 = performance.now();
  const sess = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'] });
  const load_ms = performance.now() - t0;

  const inName = sess.inputNames[0];
  const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);

  for (let i = 0; i < warmup; i++) {
    await sess.run({ [inName]: tensor });
  }
  const times = [];
  for (let i = 0; i < iters; i++) {
    const t = performance.now();
    await sess.run({ [inName]: tensor });
    times.push(performance.now() - t);
  }
  console.log(JSON.stringify({ load_ms, times, wasmSizesKb }));
})().catch(err => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run(
        ["node", "-e", js, str(onnx_path), str(tmp_tensor), str(warmup), str(iters)],
        capture_output=True, text=True,
    )
    if tmp_tensor.exists():
        tmp_tensor.unlink()
    if proc.returncode != 0:
        err_line = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "error"
        return {
            "name": "onnxruntime-web (Wasm 1T)",
            "scope": f"skipped ({err_line})",
            "load_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None,
        }
    data = json.loads(proc.stdout)
    largest_kb = max(data["wasmSizesKb"].values()) if data["wasmSizesKb"] else 0
    return {
        "name": "onnxruntime-web (Wasm 1T)",
        "scope": f"model only, no JS resize ({largest_kb} KB .wasm)",
        "load_ms": round(data["load_ms"], 2),
        **summarize(data["times"]),
        "ort_wasm_files_kb": data["wasmSizesKb"],
    }


def format_markdown(rows, h, w, warmup, iters):
    lines = [
        f"## Latency Benchmark (MobileNetV3-Small, {h}x{w} RGB, {warmup} warmup / {iters} timed runs)",
        "",
        "| Runtime | Scope | Model Load (ms) | Median (ms/img) | P95 (ms/img) | Min (ms/img) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "N/A"
        lines.append(
            f"| {r['name']} | {r['scope']} | {fmt(r['load_ms'])} | {fmt(r['median_ms'])} | {fmt(r['p95_ms'])} | {fmt(r['min_ms'])} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--bpk", type=Path, default=Path("out/weights/mobilenetv3_small.bpk"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    fx = GOLDEN["fixtures"][0]  # 480x640 RGB standard vision input
    h, w = fx["height"], fx["width"]
    raw_path = FIXTURES / fx["raw_path"]
    raw = raw_path.read_bytes()
    bpk = args.bpk.read_bytes()
    onnx_path = FIXTURES / GOLDEN["onnx"]

    rows = [
        bench_pipeseal_pyo3(raw, h, w, bpk, args.warmup, args.iters),
        bench_pipeseal_c(args.out, raw, h, w, bpk, args.warmup, args.iters),
        bench_pipeseal_wasm(args.out / "bindings" / "wasm" / "pkg", raw_path, h, w, args.bpk, args.warmup, args.iters),
        bench_ort_python(onnx_path, raw, h, w, threads=1, warmup=args.warmup, iters=args.iters),
        bench_ort_python(onnx_path, raw, h, w, threads=0, warmup=args.warmup, iters=args.iters),
        bench_ort_web_wasm(onnx_path, raw, h, w, args.warmup, args.iters),
    ]

    md = format_markdown(rows, h, w, args.warmup, args.iters)
    print(md)
    print(json.dumps(rows, indent=2))

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n" + md + "\n")


if __name__ == "__main__":
    main()
