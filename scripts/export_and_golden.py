#!/usr/bin/env python3
"""Export static-shape MobileNetV3-Small (N=1, N=4) and TinyVideo3DCNN (5D, opset 17) + golden fixtures."""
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

# Deterministic seeded 5D 3D-CNN ([1, 3, 4, 32, 32] -> [1, 10]) for live clip & ring-buffer stream parity
torch.manual_seed(20260601)


class TinyVideo3DCNN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv3d(3, 8, kernel_size=3, padding=1)
        self.fc = torch.nn.Linear(8, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x))
        h = h.mean(dim=4).mean(dim=3).mean(dim=2)
        return self.fc(h)


ONNX_VIDEO_PATH = OUT / "video_cnn3d.onnx"
vid_model = TinyVideo3DCNN().eval()
dummy_vid = torch.zeros(1, 3, 4, 32, 32, dtype=torch.float32)
torch.onnx.export(vid_model, dummy_vid, str(ONNX_VIDEO_PATH), **export_kwargs)
assert not ONNX_VIDEO_PATH.with_suffix(".onnx.data").exists(), "unexpected external weight file"

vid_frames = [make_pattern(48, 64, 700 + i) for i in range(10)]
vid_stream_path = OUT / "video_stream_10x48x64.bin"
vid_stream_path.write_bytes(np.stack(vid_frames, axis=0).tobytes())


def eval_video_window(indices):
    t_list = []
    for idx_f in indices:
        res_f = np.asarray(
            Image.fromarray(vid_frames[idx_f], mode="RGB").resize(
                (32, 32), resample=Image.Resampling.BILINEAR, reducing_gap=None
            )
        )
        t_list.append((res_f.astype(np.float32) / np.float32(255.0) - MEAN) / STD)
    thwc = np.stack(t_list, axis=0)
    ncthw = np.transpose(thwc, (3, 0, 1, 2))[None, ...].astype(np.float32)
    with torch.no_grad():
        probs = torch.softmax(vid_model(torch.from_numpy(ncthw)).squeeze(0), dim=0)
        top3 = torch.topk(probs, k=3)
    return [
        {"class_id": int(c), "score": float(s)}
        for c, s in zip(top3.indices.tolist(), top3.values.tolist())
    ]


video_golden = {
    "onnx": ONNX_VIDEO_PATH.name,
    "frames": 10,
    "clip_frames": 4,
    "height": 48,
    "width": 64,
    "stream_path": vid_stream_path.name,
    "windows": {
        "clip_0123": eval_video_window([0, 1, 2, 3]),
        "clip_1234": eval_video_window([1, 2, 3, 4]),
        "stride2_0246": eval_video_window([0, 2, 4, 6]),
        "stride2_2468": eval_video_window([2, 4, 6, 8]),
    },
}

GOLDEN_PATH.write_text(
    json.dumps(
        {
            "onnx": ONNX_PATH.name,
            "fixtures": fixtures,
            "batch4": batch4_golden,
            "embed": embed_golden,
            "video": video_golden,
        },
        indent=2,
    )
)
print(f"exported {ONNX_PATH}, {ONNX_B4_PATH}, {ONNX_VIDEO_PATH}, and {GOLDEN_PATH} ({len(fixtures)} single + N=4 batch + L2 embed + 5D video)")
