#!/usr/bin/env python3
"""Export static-shape MobileNetV3-Small (opset 17) and golden fixtures."""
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

GOLDEN_PATH.write_text(json.dumps({"onnx": ONNX_PATH.name, "fixtures": fixtures}, indent=2))
print(f"exported {ONNX_PATH} and {GOLDEN_PATH} ({len(fixtures)} fixtures)")
