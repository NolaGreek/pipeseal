#!/usr/bin/env python3
"""Zero-placeholder cross-target, run_batch, static batch4, L2-norm, and 5D video stream parity verifier."""
import argparse
import ctypes
import json
import platform
import shutil
import struct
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
    ap.add_argument("--verify-run-batch", action="store_true")
    ap.add_argument("--out-batch4", type=Path, default=None)
    ap.add_argument("--bpk-batch4", type=Path, default=None)
    ap.add_argument("--out-embed", type=Path, default=None)
    ap.add_argument("--bpk-embed", type=Path, default=None)
    ap.add_argument("--out-video", type=Path, default=None)
    ap.add_argument("--bpk-video", type=Path, default=None)
    ap.add_argument("--video-pyo3-only", action="store_true")
    args = ap.parse_args()

    if args.video_pyo3_only:
        assert args.bpk_video and args.bpk_video.exists(), "missing --bpk-video for --video-pyo3-only"
        import pipeline  # installed out_video/bindings/python wheel
        vg = GOLDEN["video"]
        stream_raw = (FIXTURES / vg["stream_path"]).read_bytes()
        h, w = vg["height"], vg["width"]
        frame_len = h * w * 3
        frames = [stream_raw[i * frame_len : (i + 1) * frame_len] for i in range(vg["frames"])]
        vbpk = args.bpk_video.read_bytes()

        # 1. Direct 4-frame clip via pipeline.classify_video & ClassifyVideoSession
        clip_0123 = b"".join(frames[0:4])
        direct = [{"class_id": int(c), "score": float(s)} for c, s in pipeline.classify_video(clip_0123, h, w, vbpk)]
        sess_clip = pipeline.ClassifyVideoSession(vbpk)
        direct_sess = [{"class_id": int(c), "score": float(s)} for c, s in sess_clip.run(clip_0123, h, w)]
        assert direct == direct_sess
        assert [x["class_id"] for x in direct] == [x["class_id"] for x in vg["windows"]["clip_0123"]]
        max_v_drift = max_drift(direct, vg["windows"]["clip_0123"])
        assert max_v_drift < 1e-4

        # 2. Stateful ClassifyVideoStreamSession (stride=1): warmup, error guards without state mutation, bit-exact stream==clip, wraparound, reset
        st1 = pipeline.ClassifyVideoStreamSession(vbpk, frame_stride=1)
        assert not st1.is_ready() and st1.buffered_frames() == 0
        for idx in range(3):
            assert st1.push_frame(frames[idx], h, w) is None
            assert not st1.is_ready() and st1.buffered_frames() == idx + 1

        # Invalid length and mid-stream dimension change must raise ValueError WITHOUT mutating buffered_frames
        for bad_px, bh, bw in [(b"\x00" * 10, h, w), (b"\x00" * (32 * 32 * 3), 32, 32)]:
            raised = False
            try:
                st1.push_frame(bad_px, bh, bw)
            except ValueError:
                raised = True
            assert raised, "expected ValueError on bad frame length / mid-stream dim change"
        assert st1.buffered_frames() == 3

        out_f3 = st1.push_frame(frames[3], h, w)
        assert out_f3 is not None and st1.is_ready() and st1.buffered_frames() == 4
        got_0123 = [{"class_id": int(c), "score": float(s)} for c, s in out_f3]
        assert got_0123 == direct, "PyO3 stream_0123 must be bit-identical to direct clip"

        out_f4 = st1.push_frame(frames[4], h, w)
        assert out_f4 is not None
        got_1234 = [{"class_id": int(c), "score": float(s)} for c, s in out_f4]
        assert [x["class_id"] for x in got_1234] == [x["class_id"] for x in vg["windows"]["clip_1234"]]
        max_v_drift = max(max_v_drift, max_drift(got_1234, vg["windows"]["clip_1234"]))

        st1.reset()
        assert not st1.is_ready() and st1.buffered_frames() == 0

        # 3. Stateful ClassifyVideoStreamSession (stride=2) across all 10 frames
        st2 = pipeline.ClassifyVideoStreamSession(vbpk, frame_stride=2)
        emitted = []
        for idx, fr in enumerate(frames):
            res = st2.push_frame(fr, h, w)
            if res is not None:
                emitted.append((idx, [{"class_id": int(c), "score": float(s)} for c, s in res]))
        assert [i for i, _ in emitted] == [6, 8], f"expected stride=2 emissions at [6, 8], got {[i for i, _ in emitted]}"
        for label, (_, got) in zip(["stride2_0246", "stride2_2468"], emitted):
            assert [x["class_id"] for x in got] == [x["class_id"] for x in vg["windows"][label]]
            max_v_drift = max(max_v_drift, max_drift(got, vg["windows"][label]))
        assert max_v_drift < 1e-4

        print(json.dumps({
            "video_pyo3": {
                "status": "pass",
                "clip_stream_bit_exact": True,
                "stride2_emit_frames": [6, 8],
                "max_golden_drift": round(max_v_drift, 9),
            }
        }, indent=2))
        return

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

    if args.verify_run_batch:
        items = [
            ((FIXTURES / fx["raw_path"]).read_bytes(), fx["height"], fx["width"], fx["top5"])
            for fx in GOLDEN["fixtures"]
        ]
        if "pyo3" in targets:
            import pipeline
            sess = pipeline.ClassifySession(bpk_bytes)
            py_batch = sess.run_batch([(raw, h, w) for raw, h, w, _ in items])
            assert len(py_batch) == len(items)
            for idx, (row, (_, _, _, exp)) in enumerate(zip(py_batch, items)):
                got = [{"class_id": int(c), "score": float(s)} for c, s in row]
                assert [x["class_id"] for x in got] == [x["class_id"] for x in exp], f"pyo3 run_batch rank mismatch {idx}"
                assert max_drift(got, exp) < 1e-4

        if "c" in targets:
            u8p = ctypes.POINTER(ctypes.c_uint8)
            c_lib.classify_session_create.argtypes = [u8p, ctypes.c_size_t]
            c_lib.classify_session_create.restype = ctypes.c_void_p
            c_lib.classify_session_run_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(u8p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(CPrediction),
                ctypes.c_size_t,
            ]
            c_lib.classify_session_run_batch.restype = ctypes.c_ssize_t
            c_lib.classify_session_free.argtypes = [ctypes.c_void_p]
            c_lib.classify_session_free.restype = None

            bpk_buf = (ctypes.c_uint8 * len(bpk_bytes)).from_buffer_copy(bpk_bytes)
            handle = c_lib.classify_session_create(bpk_buf, len(bpk_bytes))
            assert handle, "classify_session_create failed"
            try:
                cnt = len(items)
                bufs = [(ctypes.c_uint8 * len(raw)).from_buffer_copy(raw) for raw, _, _, _ in items]
                ptrs = (u8p * cnt)(*[ctypes.cast(b, u8p) for b in bufs])
                lens = (ctypes.c_size_t * cnt)(*[len(raw) for raw, _, _, _ in items])
                hs = (ctypes.c_size_t * cnt)(*[h for _, h, _, _ in items])
                ws = (ctypes.c_size_t * cnt)(*[w for _, _, w, _ in items])
                out_buf = (CPrediction * (cnt * 5))()
                written = c_lib.classify_session_run_batch(handle, ptrs, lens, hs, ws, cnt, out_buf, cnt * 5)
                assert written == cnt * 5, f"classify_session_run_batch returned {written}"
                for idx, (_, _, _, exp) in enumerate(items):
                    got = [
                        {"class_id": int(out_buf[idx * 5 + j].class_id), "score": float(out_buf[idx * 5 + j].score)}
                        for j in range(5)
                    ]
                    assert [x["class_id"] for x in got] == [x["class_id"] for x in exp]
                    assert max_drift(got, exp) < 1e-4
            finally:
                c_lib.classify_session_free(handle)

        if "wasm" in targets:
            concat_bytes = b"".join(raw for raw, _, _, _ in items)
            meta = {
                "lens": [len(raw) for raw, _, _, _ in items],
                "heights": [h for _, h, _, _ in items],
                "widths": [w for _, _, w, _ in items],
            }
            with tempfile.TemporaryDirectory() as td:
                cpath = Path(td) / "concat.bin"
                cpath.write_bytes(concat_bytes)
                js = (
                    "const fs=require('fs'); const m=require(process.argv[1]);"
                    "const px=fs.readFileSync(process.argv[2]); const bpk=fs.readFileSync(process.argv[3]);"
                    "const meta=JSON.parse(process.argv[4]);"
                    "const sess=new m.WasmClassifySession(bpk);"
                    "const res=sess.run_batch(px, Uint32Array.from(meta.lens), Uint32Array.from(meta.heights), Uint32Array.from(meta.widths));"
                    "const out=res.map(p=>({class_id:p.class_id, score:p.score}));"
                    "res.forEach(p=>p.free()); sess.free(); console.log(JSON.stringify(out));"
                )
                proc = subprocess.run(
                    ["node", "-e", js, str(wasm_pkg.resolve()), str(cpath), str(args.bpk), json.dumps(meta)],
                    capture_output=True, text=True, check=True,
                )
                flat = json.loads(proc.stdout)
                assert len(flat) == len(items) * 5
                for idx, (_, _, _, exp) in enumerate(items):
                    got = flat[idx * 5 : (idx + 1) * 5]
                    assert [x["class_id"] for x in got] == [x["class_id"] for x in exp]
                    assert max_drift(got, exp) < 1e-4
        report["run_batch_heterogeneous"] = {"status": "pass", "images": len(items), "targets": targets}

    if args.out_batch4 and args.bpk_batch4:
        b4 = GOLDEN["batch4"]
        b4_raw = (FIXTURES / b4["raw_path"]).read_bytes()
        b4_bpk = args.bpk_batch4.read_bytes()
        ext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
        prefix = "" if platform.system() == "Windows" else "lib"
        lib_b4 = ctypes.CDLL(str(args.out_batch4 / "target" / "release" / f"{prefix}pipeline_c{ext}"))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        lib_b4.classify_batch4_c.argtypes = [
            u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            u8p, ctypes.c_size_t, ctypes.POINTER(CPrediction), ctypes.c_size_t,
        ]
        lib_b4.classify_batch4_c.restype = ctypes.c_ssize_t
        px_buf = (ctypes.c_uint8 * len(b4_raw)).from_buffer_copy(b4_raw)
        bpk_buf = (ctypes.c_uint8 * len(b4_bpk)).from_buffer_copy(b4_bpk)
        out_buf = (CPrediction * 20)()
        n = lib_b4.classify_batch4_c(px_buf, len(b4_raw), b4["height"], b4["width"], bpk_buf, len(b4_bpk), out_buf, 20)
        assert n == 20, f"classify_batch4_c failed with {n}"
        b4_max_drift = 0.0
        for r in range(4):
            got_row = [{"class_id": int(out_buf[r * 5 + j].class_id), "score": float(out_buf[r * 5 + j].score)} for j in range(5)]
            assert [x["class_id"] for x in got_row] == [x["class_id"] for x in b4["rows"][r]]
            b4_max_drift = max(b4_max_drift, max_drift(got_row, b4["rows"][r]))
        assert b4_max_drift < 1e-4, f"batch4 golden drift {b4_max_drift}"
        report["static_batch4_c"] = {"status": "pass", "batch": 4, "max_golden_drift": round(b4_max_drift, 7)}

    if args.out_embed and args.bpk_embed:
        em = GOLDEN["embed"]
        em_raw_path = FIXTURES / em["raw_path"]
        em_raw = em_raw_path.read_bytes()
        em_bpk = args.bpk_embed.read_bytes()
        exp_vec = list(struct.unpack(f"<{em['dim']}f", (FIXTURES / em["l2_path"]).read_bytes()))

        ext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
        prefix = "" if platform.system() == "Windows" else "lib"
        lib_em = ctypes.CDLL(str(args.out_embed / "target" / "release" / f"{prefix}pipeline_c{ext}"))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        lib_em.embed_image_c.argtypes = [
            u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            u8p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        lib_em.embed_image_c.restype = ctypes.c_ssize_t
        px_buf = (ctypes.c_uint8 * len(em_raw)).from_buffer_copy(em_raw)
        bpk_buf = (ctypes.c_uint8 * len(em_bpk)).from_buffer_copy(em_bpk)
        out_f32 = (ctypes.c_float * em["dim"])()
        n = lib_em.embed_image_c(px_buf, len(em_raw), em["height"], em["width"], bpk_buf, len(em_bpk), out_f32, em["dim"])
        assert n == em["dim"], f"embed_image_c failed with {n}"
        c_vec = [float(out_f32[i]) for i in range(n)]
        c_drift = max(abs(a - b) for a, b in zip(c_vec, exp_vec))
        assert c_drift < 1e-4, f"embed C drift {c_drift}"

        wasm_em_pkg = args.out_embed / "bindings" / "wasm" / "pkg"
        js_em = (
            "const fs=require('fs'); const m=require(process.argv[1]);"
            "const px=fs.readFileSync(process.argv[2]); const bpk=fs.readFileSync(process.argv[5]);"
            "const res=m.embed_image(px, Number(process.argv[3]), Number(process.argv[4]), bpk);"
            "console.log(JSON.stringify({is_f32: res instanceof Float32Array, values: Array.from(res)}));"
        )
        proc = subprocess.run(
            ["node", "-e", js_em, str(wasm_em_pkg.resolve()), str(em_raw_path), str(em["height"]), str(em["width"]), str(args.bpk_embed)],
            capture_output=True, text=True, check=True,
        )
        w_data = json.loads(proc.stdout)
        assert w_data["is_f32"] is True, "Wasm embed_image did not return Float32Array"
        w_drift = max(abs(a - b) for a, b in zip(w_data["values"], exp_vec))
        cw_drift = max(abs(a - b) for a, b in zip(c_vec, w_data["values"]))
        assert w_drift < 1e-4 and cw_drift < 1e-5
        report["embed_l2_norm"] = {
            "status": "pass",
            "dim": em["dim"],
            "wasm_float32array": True,
            "c_golden_drift": round(c_drift, 7),
            "wasm_golden_drift": round(w_drift, 7),
            "c_vs_wasm_drift": round(cw_drift, 7),
        }

    if args.out_video and args.bpk_video:
        vg = GOLDEN["video"]
        stream_path = FIXTURES / vg["stream_path"]
        stream_raw = stream_path.read_bytes()
        vh, vw = vg["height"], vg["width"]
        frame_len = vh * vw * 3
        vframes = [stream_raw[i * frame_len : (i + 1) * frame_len] for i in range(vg["frames"])]
        vbpk = args.bpk_video.read_bytes()

        # 1. Native C ABI direct clip + stateful ring-buffer stream (stride=1 & stride=2)
        ext = {"Linux": ".so", "Darwin": ".dylib", "Windows": ".dll"}[platform.system()]
        prefix = "" if platform.system() == "Windows" else "lib"
        lib_v = ctypes.CDLL(str(args.out_video / "target" / "release" / f"{prefix}pipeline_c{ext}"))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        lib_v.classify_video_c.argtypes = [
            u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            u8p, ctypes.c_size_t, ctypes.POINTER(CPrediction), ctypes.c_size_t,
        ]
        lib_v.classify_video_c.restype = ctypes.c_ssize_t
        lib_v.classify_video_stream_create.argtypes = [u8p, ctypes.c_size_t, ctypes.c_size_t]
        lib_v.classify_video_stream_create.restype = ctypes.c_void_p
        lib_v.classify_video_stream_push_frame.argtypes = [
            ctypes.c_void_p, u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(CPrediction), ctypes.c_size_t,
        ]
        lib_v.classify_video_stream_push_frame.restype = ctypes.c_ssize_t
        lib_v.classify_video_stream_buffered_frames.argtypes = [ctypes.c_void_p]
        lib_v.classify_video_stream_buffered_frames.restype = ctypes.c_size_t
        lib_v.classify_video_stream_reset.argtypes = [ctypes.c_void_p]
        lib_v.classify_video_stream_reset.restype = None
        lib_v.classify_video_stream_free.argtypes = [ctypes.c_void_p]
        lib_v.classify_video_stream_free.restype = None

        clip_0123 = b"".join(vframes[0:4])
        c_clip_buf = (ctypes.c_uint8 * len(clip_0123)).from_buffer_copy(clip_0123)
        c_bpk_buf = (ctypes.c_uint8 * len(vbpk)).from_buffer_copy(vbpk)
        c_out = (CPrediction * 3)()
        n_direct = lib_v.classify_video_c(c_clip_buf, len(clip_0123), vh, vw, c_bpk_buf, len(vbpk), c_out, 3)
        assert n_direct == 3, f"classify_video_c failed with {n_direct}"
        c_direct = [{"class_id": int(c_out[i].class_id), "score": float(c_out[i].score)} for i in range(3)]
        assert [x["class_id"] for x in c_direct] == [x["class_id"] for x in vg["windows"]["clip_0123"]]
        c_v_drift = max_drift(c_direct, vg["windows"]["clip_0123"])

        # C ABI stream stride=1
        st1 = lib_v.classify_video_stream_create(c_bpk_buf, len(vbpk), 1)
        assert st1, "classify_video_stream_create failed"
        try:
            for idx in range(3):
                fbuf = (ctypes.c_uint8 * frame_len).from_buffer_copy(vframes[idx])
                rc = lib_v.classify_video_stream_push_frame(st1, fbuf, frame_len, vh, vw, c_out, 3)
                assert rc == 0 and lib_v.classify_video_stream_buffered_frames(st1) == idx + 1
            # Mid-stream bad dim must fail with -2 without mutating buffered_frames
            bad_dim_buf = (ctypes.c_uint8 * (32 * 32 * 3))()
            assert lib_v.classify_video_stream_push_frame(st1, bad_dim_buf, 32 * 32 * 3, 32, 32, c_out, 3) == -2
            assert lib_v.classify_video_stream_buffered_frames(st1) == 3

            f3 = (ctypes.c_uint8 * frame_len).from_buffer_copy(vframes[3])
            assert lib_v.classify_video_stream_push_frame(st1, f3, frame_len, vh, vw, c_out, 3) == 3
            c_stream_0123 = [{"class_id": int(c_out[i].class_id), "score": float(c_out[i].score)} for i in range(3)]
            assert c_stream_0123 == c_direct

            f4 = (ctypes.c_uint8 * frame_len).from_buffer_copy(vframes[4])
            assert lib_v.classify_video_stream_push_frame(st1, f4, frame_len, vh, vw, c_out, 3) == 3
            c_stream_1234 = [{"class_id": int(c_out[i].class_id), "score": float(c_out[i].score)} for i in range(3)]
            assert [x["class_id"] for x in c_stream_1234] == [x["class_id"] for x in vg["windows"]["clip_1234"]]
            c_v_drift = max(c_v_drift, max_drift(c_stream_1234, vg["windows"]["clip_1234"]))

            lib_v.classify_video_stream_reset(st1)
            assert lib_v.classify_video_stream_buffered_frames(st1) == 0
        finally:
            lib_v.classify_video_stream_free(st1)

        # C ABI stream stride=2
        st2 = lib_v.classify_video_stream_create(c_bpk_buf, len(vbpk), 2)
        assert st2
        c_s2_windows = {}
        try:
            for idx, fr in enumerate(vframes):
                fbuf = (ctypes.c_uint8 * frame_len).from_buffer_copy(fr)
                rc = lib_v.classify_video_stream_push_frame(st2, fbuf, frame_len, vh, vw, c_out, 3)
                if rc > 0:
                    assert rc == 3
                    c_s2_windows[idx] = [{"class_id": int(c_out[i].class_id), "score": float(c_out[i].score)} for i in range(3)]
        finally:
            lib_v.classify_video_stream_free(st2)
        assert sorted(c_s2_windows.keys()) == [6, 8]
        for f_idx, label in [(6, "stride2_0246"), (8, "stride2_2468")]:
            assert [x["class_id"] for x in c_s2_windows[f_idx]] == [x["class_id"] for x in vg["windows"][label]]
            c_v_drift = max(c_v_drift, max_drift(c_s2_windows[f_idx], vg["windows"][label]))
        assert c_v_drift < 1e-4

        # 2. Wasm SIMD direct clip + WasmClassifyVideoStreamSession (stride=1 & stride=2)
        wasm_v_pkg = args.out_video / "bindings" / "wasm" / "pkg"
        js_vid = (
            "const fs=require('fs'); const m=require(process.argv[1]);"
            "const stream=fs.readFileSync(process.argv[2]); const bpk=fs.readFileSync(process.argv[3]);"
            "const h=Number(process.argv[4]), w=Number(process.argv[5]), fl=h*w*3;"
            "const frames=[]; for(let i=0;i<10;i++) frames.push(stream.subarray(i*fl,(i+1)*fl));"
            "const toArr=(xs)=>{const o=xs.map(p=>({class_id:p.class_id,score:p.score})); xs.forEach(p=>p.free()); return o;};"
            "const direct=toArr(m.classify_video(stream.subarray(0,4*fl), h, w, bpk));"
            "const s1=new m.WasmClassifyVideoStreamSession(bpk, 1);"
            "if(s1.is_ready() || s1.buffered_frames()!==0) throw new Error('bad init');"
            "for(let i=0;i<3;i++){ const r=toArr(s1.push_frame(frames[i],h,w)); if(r.length!==0 || s1.is_ready() || s1.buffered_frames()!==i+1) throw new Error('bad warmup'); }"
            "let threw=false; try{ s1.push_frame(new Uint8Array(32*32*3), 32, 32); }catch(e){ threw=true; }"
            "if(!threw || s1.buffered_frames()!==3) throw new Error('dim guard mutated state');"
            "const w0123=toArr(s1.push_frame(frames[3],h,w));"
            "if(!s1.is_ready() || s1.buffered_frames()!==4) throw new Error('not ready');"
            "const w1234=toArr(s1.push_frame(frames[4],h,w));"
            "s1.reset(); if(s1.is_ready() || s1.buffered_frames()!==0) throw new Error('bad reset'); s1.free();"
            "const s2=new m.WasmClassifyVideoStreamSession(bpk, 2); const s2out={};"
            "for(let i=0;i<10;i++){ const r=toArr(s2.push_frame(frames[i],h,w)); if(r.length>0) s2out[i]=r; }"
            "s2.free();"
            "console.log(JSON.stringify({direct, w0123, w1234, s2out}));"
        )
        proc = subprocess.run(
            ["node", "-e", js_vid, str(wasm_v_pkg.resolve()), str(stream_path), str(args.bpk_video), str(vh), str(vw)],
            capture_output=True, text=True, check=True,
        )
        wv = json.loads(proc.stdout)
        assert wv["w0123"] == wv["direct"], "Wasm stream_0123 must be bit-identical to direct clip"
        assert sorted(int(k) for k in wv["s2out"].keys()) == [6, 8]
        w_v_drift = max(
            max_drift(wv["w0123"], vg["windows"]["clip_0123"]),
            max_drift(wv["w1234"], vg["windows"]["clip_1234"]),
            max_drift(wv["s2out"]["6"], vg["windows"]["stride2_0246"]),
            max_drift(wv["s2out"]["8"], vg["windows"]["stride2_2468"]),
        )
        cw_v_drift = max(
            max_drift(c_direct, wv["direct"]),
            max_drift(c_stream_1234, wv["w1234"]),
            max_drift(c_s2_windows[6], wv["s2out"]["6"]),
            max_drift(c_s2_windows[8], wv["s2out"]["8"]),
        )
        assert w_v_drift < 1e-4 and cw_v_drift < 1e-5
        report["video_cnn3d_stream"] = {
            "status": "pass",
            "targets": ["c", "wasm"],
            "clip_stream_bit_exact": True,
            "stride2_emit_frames": [6, 8],
            "c_golden_drift": round(c_v_drift, 9),
            "wasm_golden_drift": round(w_v_drift, 9),
            "c_vs_wasm_drift": round(cw_v_drift, 9),
        }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
