"""Where does the player look 8, 5, 3, 2 and 1 seconds before his hand comes?

python src/before_hand.py              from data/thinking.csv and data/kernels.npz, writes data/before_hand.csv
python src/before_hand.py videos 12    reads the faces and the hand in your videos, writes work/thinking.csv and work/thinking.npz

Each game is read by a model that never saw it. "hand" is the part of the board that moves around that instant.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from board import GAMES, corners, same_side
from train import HEAD, head_kernel, leave_one_game_out, load

SECONDS, HAND = (1, 2, 3, 5, 8), 0.03                      # a hand is there when 3% of the board changes


def raw_gaze(without=None):
    """Gaze before calibration, seen from the player's side, for each line of data/thinking.csv."""
    d, y, kernel = load()
    t, h = pd.read_csv("data/thinking.csv"), d[["head_x", "head_y"]].to_numpy()
    heads = head_kernel((t[["head_x", "head_y"]].to_numpy() - h.mean(0)) / h.std(0), (h - h.mean(0)) / h.std(0))
    cross = np.load("data/kernels.npz")["thinking"].astype(float) + HEAD * heads
    return t, leave_one_game_out((kernel, cross), y, d.game.to_numpy(), t.game.to_numpy(), without)


def hand_share(game, take):
    """Part of the board that differs from its usual look, 5 times per second, from 12 s before the hand to the hand."""
    from touches import frames
    c = corners(game)
    (x, y), (w, h) = (c.min(0) - [30, 40]).astype(int) // 2 * 2, (c.max(0) - c.min(0) + [60, 70]).astype(int) // 2 * 2
    clip = frames(game, take - 12, 12.1, (x, y, w, h))[::2]
    clip = np.array([cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for f in clip]).astype(np.int16)
    board = np.zeros(clip.shape[1:3], np.uint8)
    cv2.fillConvexPoly(board, np.int32((c - [x, y]) / 2), 1)
    moving = (np.abs(clip - np.median(clip, 0)).max(3) > 40) & (board > 0)
    return moving.sum((1, 2)) / board.sum()


def read_videos(games):
    from ultralytics import YOLO

    from features import describe
    from touches import face, frames, head
    Path("work/thinking").mkdir(parents=True, exist_ok=True)
    pose, rows, faces = YOLO("yolov8n-pose.pt"), [], []
    d = pd.read_csv("work/touches.csv")
    for (game, ply), m in d[d.game.isin(games)].groupby(["game", "ply"]):
        when, start = m.set_index("event").video_time, GAMES[str(game)]["times"][ply - 2] if ply > 1 else 0
        if len(when) < 2 or start is None or when["take"] < 12:
            continue
        middle, black, share = corners(game).mean(0), ply % 2 == 0, hand_share(game, when["take"])
        for s in SECONDS:
            if when["take"] - s < start:                   # the other player had not played yet
                continue
            f = frames(game, when["take"] - s, 0.1, (0, 0, 1440, 900))[0]
            xy = head(pose, f, black, middle[0])
            if xy is None:
                continue
            crop, (hx, hy) = face(f, xy), (xy - middle) / 100
            cv2.imwrite(f"work/thinking/g{game:02d}_{ply:03d}_{s}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
            faces.append(describe([crop[:, ::-1] if black else crop])[0].ravel())
            rows.append(dict(game=game, ply=ply, seconds_before=s, head_x=round(-hx if black else hx, 4), head_y=round(hy, 4),
                             hand=round(float(share[max(0, 60 - 5 * s - 13):60 - 5 * s + 3].max()), 3)))
    x = np.load("work/faces.npz")["x"]
    mean, std = x.mean(0), x.std(0) + 1e-6
    pd.DataFrame(rows).to_csv("work/thinking.csv", index=False)
    np.savez_compressed("work/thinking.npz", thinking=((np.array(faces) - mean) / std @ ((x - mean) / std).T / x.shape[1]).astype(np.float16))
    print(len(rows), "instants")


def main():
    t, p = raw_gaze()
    t["gaze_file"], t["gaze_rank"] = p[:, 0].round(3), same_side(p[:, 1], t.ply % 2 == 0).round(3)
    t["hand_over_board"] = t.hand >= HAND
    t[["game", "ply", "seconds_before", "gaze_file", "gaze_rank", "hand_over_board"]].to_csv("data/before_hand.csv", index=False)
    print(len(t), "gaze points,", int(t.hand_over_board.sum()), "with a hand over the board")


if __name__ == "__main__":
    if sys.argv[1:2] == ["videos"]:
        read_videos(list(map(int, sys.argv[2:])))
    else:
        main()
