"""Describe each face with DINOv2, the whole face and the eyes, and compare all faces two by two.

python src/features.py        after touches.py, writes work/kernels.npz and work/faces.npz
python src/features.py data   faces of data/touches.csv and data/thinking.csv, writes data/kernels.npz too
"""
import sys

import cv2
import numpy as np
import pandas as pd
import torch

MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
EYES = np.s_[45:145, 35:135]                               # part of the 200 px face where the eyes are
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_net = None


def describe(images):
    """DINOv2 ViT-L/14 patches averaged on a 6 x 6 grid: 1024 values for the face, then 1024 for the eyes."""
    global _net
    if _net is None:
        _net = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitl14").eval().to(DEVICE)
    out = []
    for i in range(0, len(images), 24):
        views = [v for f in images[i:i + 24] for v in (f, f[EYES])]
        x = np.stack([(cv2.resize(v, (336, 336), interpolation=cv2.INTER_CUBIC)[..., ::-1] / 255 - MEAN) / STD for v in views])
        with torch.no_grad(), torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
            f = _net.get_intermediate_layers(torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32, device=DEVICE), n=1, reshape=True)[0]
        out.append(torch.nn.functional.adaptive_avg_pool2d(f.float(), 6).reshape(-1, 2048, 6, 6).cpu().numpy())
    return np.concatenate(out)


def touch_features(touches):
    """Mean of the three images of each touch. Both players are seen from the same side."""
    faces = []
    for t in touches.itertuples():
        strip = cv2.imread(f"work/faces/g{t.game:02d}_{t.ply:03d}_{t.event}.jpg")
        faces += [strip[:, i:i + 200][:, ::-1 if t.side == "black" else 1] for i in (0, 200, 400)]
    return describe(faces).reshape(len(touches), 3, -1).mean(1)


def thinking_features(thinking):
    return describe([cv2.imread(f"work/thinking/g{t.game:02d}_{t.ply:03d}_{t.seconds_before}.jpg")[:, ::-1 if t.ply % 2 == 0 else 1]
                     for t in thinking.itertuples()]).reshape(len(thinking), -1)


if __name__ == "__main__":
    folder = "data" if sys.argv[1:] == ["data"] else "work"
    x = touch_features(pd.read_csv(f"{folder}/touches.csv"))
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    kernels = dict(touches=(z @ z.T / z.shape[1]).astype(np.float16))
    if folder == "data":
        t = (thinking_features(pd.read_csv("data/thinking.csv")) - mean) / std
        kernels["thinking"] = (t @ z.T / z.shape[1]).astype(np.float16)
    np.savez_compressed(f"{folder}/kernels.npz", **kernels)
    np.savez_compressed("work/faces.npz", x=x)
    print(x.shape)
