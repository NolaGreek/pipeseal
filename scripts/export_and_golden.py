#!/usr/bin/env python3
"""Export static-shape MobileNetV3-Small (N=1 and N=4, opset 17) and golden fixtures."""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

assert int(PIL.__version__.split(".")[0]) < 13, f"requires Pillow < 13, found {PIL.__version__}"

OUT = Path("fixtures")
OUT.mkdir(exist_ok=True)
ONNX_PATH = OUT / "mobilenetv3_small.onnx"
ONNX_B4_PATH = OUT / "mobilenetv3_small_b4.onnx"
GOLDEN_PATH = OUT / "golden.json"

model = torchvision.models.mobilenet_v3_small(weights="DEFAULT").eval()
dummy = torch.randn(1, 3, 224, 224)

export_kwargs = dict(
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes=None,
    do_constant_folding=True,
)
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    export_kwargs["dynamo"] = False

torch.onnx.export(model, dummy, str(ONNX_PATH), **export_kwargs)
assert not ONNX_PATH.with_suffix(".onnx.data").exists(), "unexpected external weight file"

dummy_b4 = torch.randn(4, 3, 224, 224)
torch.onnx.export(model, dummy_b4, str(ONNX_B4_PATH), **export_kwargs)
assert not ONNX_B4_PATH.with_suffix(".onnx.data").exists(), "unexpected external weight file"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_pattern(h: int, w: int, seed: int) -> np.ndarray:
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    r = ((np.sin(x / (12.0 + seed)) * 0.5 + 0.5) * 255.0).astype(np.uint8)
    g = ((np.cos(y / (15.0 + seed)) * 0.5 + 0.5) * 255.0).astype(np.uint8)
    b = (((x + y) / 2.0) % 256.0).astype(np.uint8)
    return np.stack([np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), b], axis=-1).copy()


CASES = [(480, 640), (113, 197), (511, 257), (224, 224), (300, 128)]
fixtures = []

for idx, (h, w) in enumerate(CASES):
    arr = make_pattern(h, w, idx)
    raw_path = OUT / f"img_{h}x{w}.bin"
    raw_path.write_bytes(arr.tobytes())

    resized = np.asarray(
        Image.fromarray(arr, mode="RGB").resize(
            (224, 224), resample=Image.Resampling.BILINEAR, reducing_gap=None
        )
    )
    resized_sha = hashlib.sha256(resized.tobytes()).hexdigest()

    nchw = np.transpose((resized.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))[None, ...]
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(nchw)), dim=1)
        top5 = torch.topk(probs, k=5, dim=1)

    fixtures.append({
        "height": h,
        "width": w,
        "raw_path": raw_path.name,
        "resized_sha256": resized_sha,
        "top5": [
            {"class_id": int(c), "score": float(s)}
            for c, s in zip(top5.indices[0].tolist(), top5.values[0].tolist())
        ],
    })

# Static N=4 batch golden + single-image L2-norm golden
b4_frames = []
b4_nchw_list = []
for b_idx in range(4):
    arr_b = make_pattern(64, 64, 100 + b_idx)
    b4_frames.append(arr_b)
    res_b = np.asarray(
        Image.fromarray(arr_b, mode="RGB").resize(
            (224, 224), resample=Image.Resampling.BILINEAR, reducing_gap=None
        )
    )
    b4_nchw_list.append(np.transpose((res_b.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1)))

b4_raw_path = OUT / "batch4_64x64.bin"
b4_raw_path.write_bytes(np.stack(b4_frames, axis=0).tobytes())
b4_nchw = np.stack(b4_nchw_list, axis=0).astype(np.float32)

with torch.no_grad():
    b4_logits = model(torch.from_numpy(b4_nchw))
    b4_probs = torch.softmax(b4_logits, dim=1)
    b4_top5 = torch.topk(b4_probs, k=5, dim=1)

    first_raw = np.frombuffer((OUT / fixtures[0]["raw_path"]).read_bytes(), dtype=np.uint8).reshape(
        fixtures[0]["height"], fixtures[0]["width"], 3
    )
    first_res = np.asarray(
        Image.fromarray(first_raw, mode="RGB").resize(
            (224, 224), resample=Image.Resampling.BILINEAR, reducing_gap=None
        )
    )
    first_nchw = np.transpose((first_res.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))[None, ...]
    first_logits = model(torch.from_numpy(first_nchw)).squeeze(0)
    first_l2 = torch.nn.functional.normalize(first_logits, p=2.0, dim=0, eps=1e-12)

first_l2_path = OUT / "embed_480x640_f32.bin"
first_l2_path.write_bytes(first_l2.numpy().astype("<f4").tobytes())

batch4_golden = {
    "onnx": ONNX_B4_PATH.name,
    "batch": 4,
    "height": 64,
    "width": 64,
    "raw_path": b4_raw_path.name,
    "rows": [
        [
            {"class_id": int(c), "score": float(s)}
            for c, s in zip(b4_top5.indices[r].tolist(), b4_top5.values[r].tolist())
        ]
        for r in range(4)
    ],
}
embed_golden = {
    "height": fixtures[0]["height"],
    "width": fixtures[0]["width"],
    "raw_path": fixtures[0]["raw_path"],
    "dim": 1000,
    "l2_path": first_l2_path.name,
}

GOLDEN_PATH.write_text(
    json.dumps(
        {
            "onnx": ONNX_PATH.name,
            "fixtures": fixtures,
            "batch4": batch4_golden,
            "embed": embed_golden,
        },
        indent=2,
    )
)
print(f"exported {ONNX_PATH}, {ONNX_B4_PATH}, and {GOLDEN_PATH} ({len(fixtures)} single + N=4 batch + L2 embed)")
