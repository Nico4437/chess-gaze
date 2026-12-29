"""Write the models used on new videos.

python src/export.py        models/gaze.npz, learned on all the games
python src/export.py 13     models/gaze_without_13.npz and models/without_13.json, for a test on game 13

The .npz files need work/faces.npz, which features.py makes from the videos. The .json files do not.
Nothing in the files "without 13" comes from game 13, not even through a model that would have seen it.
"""
import json
import sys
from pathlib import Path

import numpy as np

import calibrate
from before_hand import HAND, raw_gaze
from predict import learn, load as load_moves
from train import HEAD, RIDGE, head_kernel, leave_one_game_out, load


def face_model(path, without):
    d, y, _ = load()
    k, x = (d.game != without).to_numpy(), np.load("work/faces.npz")["x"]
    if len(x) != len(d):
        sys.exit(f"work/faces.npz has {len(x)} faces, data/touches.csv has {len(d)} touches")
    x, y, h = x[k], y[k], d.loc[k, ["head_x", "head_y"]].to_numpy()
    mean, std, head_mean, head_std = x.mean(0), x.std(0) + 1e-6, h.mean(0), h.std(0)
    x, h = (x - mean) / std, (h - head_mean) / head_std
    a = np.linalg.solve(x @ x.T / x.shape[1] + HEAD * head_kernel(h, h) + RIDGE * np.eye(len(x)), y - y.mean(0))
    np.savez_compressed(path, face=(x.T @ a / x.shape[1]).astype(np.float32), mean=mean.astype(np.float32), std=std.astype(np.float32),
                        head=a.astype(np.float32), heads=h.astype(np.float32), head_mean=head_mean, head_std=head_std, centre=y.mean(0))


def corrections(path, without):
    """Calibration and weights of the engines and of the gaze."""
    d, y, kernel = load()
    game = d.game.to_numpy()
    raw, k = leave_one_game_out((kernel, kernel), y, game, game, without), game != without
    t, p = raw_gaze(without)
    keep = ((t.hand < HAND) & (t.game != without)).to_numpy()
    t, p = t[keep].reset_index(drop=True), p[keep]
    out = calibrate.final(raw[k], y[k], t, p)
    moves = load_moves(calibrate.leave_one_game_out(raw[k], y[k], game[k], t, p))
    out["weights"] = {parts: learn([np.hstack([m[q] for q in parts]) for m in moves], [m["played"] for m in moves]).round(4).tolist() for parts in ("sm", "smg")}
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    without = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if without:
        corrections(f"models/without_{without}.json", without)
    if Path("work/faces.npz").exists():
        face_model(f"models/gaze_without_{without}.npz" if without else "models/gaze.npz", without)
    else:
        print("no work/faces.npz: the face model was not written")
