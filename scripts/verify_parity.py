#!/usr/bin/env python3
"""Zero-placeholder cross-target and golden parity verifier."""
import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

FIXTURES = Path("fixtures")
GOLDEN = json.loads((FIXTURES / "golden.json").read_text())


class CPrediction(ctypes.Structure):
    _fields_ = [("class_id", ctypes.c_uint32), ("score", ctypes.c_float)]


def run_pyo3(raw: bytes, h: int, w: int, bpk: bytes):
    import pipeline  # compiled PyO3 extension
    return [{"class_id": int(c), "score": float(s)} for c, s in pipeline.classify(raw, h, w, bpk)]


def load_c_lib(out_dir: Path):
    ext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
    prefix = "" if platform.system() == "Windows" else "lib"
    lib_path = out_dir / "target" / "release" / f"{prefix}pipeline_c{ext}"
    if not lib_path.exists():
        raise FileNotFoundError(f"C ABI library missing: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.classify_c.argtypes = [
        u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        u8p, ctypes.c_size_t, ctypes.POINTER(CPrediction), ctypes.c_size_t,
    ]
    lib.classify_c.restype = ctypes.c_ssize_t
    return lib


def run_c(lib, raw: bytes, h: int, w: int, bpk: bytes, k: int = 5):
    px_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    bpk_buf = (ctypes.c_uint8 * len(bpk)).from_buffer_copy(bpk)
    out_buf = (CPrediction * k)()
    n = lib.classify_c(px_buf, len(raw), h, w, bpk_buf, len(bpk), out_buf, k)
    assert n == k, f"classify_c failed with status {n}"
    return [{"class_id": int(out_buf[i].class_id), "score": float(out_buf[i].score)} for i in range(n)]


def run_wasm(pkg_dir: Path, raw_path: Path, h: int, w: int, bpk_path: Path):
    if not pkg_dir.exists():
        raise FileNotFoundError(f"wasm-pack package missing: {pkg_dir}")
    js = (
        "const fs=require('fs'); const m=require(process.argv[1]);"
        "const px=fs.readFileSync(process.argv[2]); const bpk=fs.readFileSync(process.argv[5]);"
        "const res=m.classify(px, Number(process.argv[3]), Number(process.argv[4]), bpk);"
        "const out=res.map(p=>({class_id:p.class_id, score:p.score}));"
        "res.forEach(p=>p.free()); console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", js, str(pkg_dir.resolve()), str(raw_path), str(h), str(w), str(bpk_path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def max_drift(a, b) -> float:
    return max(abs(x["score"] - y["score"]) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--bpk", type=Path, default=Path("out/weights/mobilenetv3_small.bpk"))
    ap.add_argument("--targets", default="pyo3,c,wasm")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    assert targets, "must specify at least one target"
    assert args.bpk.exists(), f"Burnpack weights missing: {args.bpk}"
    bpk_bytes = args.bpk.read_bytes()

    c_lib = load_c_lib(args.out) if "c" in targets else None
    wasm_pkg = args.out / "bindings" / "wasm" / "pkg"

    results = []
    for fx in GOLDEN["fixtures"]:
        raw_path = FIXTURES / fx["raw_path"]
        raw = raw_path.read_bytes()
        h, w, golden = fx["height"], fx["width"], fx["top5"]

        preds = {}
        if "pyo3" in targets:
            preds["pyo3"] = run_pyo3(raw, h, w, bpk_bytes)
        if "c" in targets:
            preds["c"] = run_c(c_lib, raw, h, w, bpk_bytes)
        if "wasm" in targets:
            preds["wasm"] = run_wasm(wasm_pkg, raw_path, h, w, args.bpk)

        keys = list(preds.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = preds[keys[i]], preds[keys[j]]
                d = max_drift(a, b)
                assert d < 1e-5, f"cross-target drift {d} ({keys[i]} vs {keys[j]}) on {h}x{w}"
                assert [x["class_id"] for x in a] == [x["class_id"] for x in b], f"rank mismatch {keys[i]} vs {keys[j]}"

        ref = preds[keys[0]]
        g_drift = max_drift(ref, golden)
        assert g_drift < 1e-4, f"golden drift {g_drift} on {h}x{w}"
        assert [x["class_id"] for x in ref] == [x["class_id"] for x in golden], f"golden rank mismatch on {h}x{w}"
        results.append({"image": f"{h}x{w}", "targets": keys, "golden_drift": round(g_drift, 7)})

    report = {"status": "pass", "results": results}
    wasm_bin = wasm_pkg / "pipeline_wasm_bg.wasm"
    if "wasm" in targets and wasm_bin.exists():
        report["wasm_raw_kb"] = round(wasm_bin.stat().st_size / 1024, 1)
        if shutil.which("wasm-opt"):
            with tempfile.TemporaryDirectory() as td:
                opt = Path(td) / "opt.wasm"
                subprocess.run(["wasm-opt", "-Oz", "-o", str(opt), str(wasm_bin)], check=True)
                report["wasm_opt_oz_kb"] = round(opt.stat().st_size / 1024, 1)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
