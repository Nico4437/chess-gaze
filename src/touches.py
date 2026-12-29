"""Find when a player takes or places a piece, and cut out the face at that moment.

The two squares of a move change their look for good when the hand comes and goes.
At these moments the true square is known without any labelling.

python src/touches.py 12        after read_broadcast.py
"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import cv2
import numpy as np
import pandas as pd

from board import GAMES, board_to_image, corners, player

FPS, SEGMENT = 10, 1200


def frames(game, start, seconds, box):
    """Video frames between two times, cut to box = (x, y, width, height)."""
    x, y, w, h = box
    out, t = [], start
    while t < start + seconds - 1e-6:
        part = int((t + 1e-6) // SEGMENT)
        end = min(start + seconds, (part + 1) * SEGMENT)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t - part * SEGMENT:.2f}",
                              "-i", f"videos/g{game:02d}_{part:02d}.mp4", "-frames:v", str(round((end - t) * FPS)),
                              "-vf", f"crop={w}:{h}:{x}:{y}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        out.append(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))
        t = end
    return np.concatenate(out)


def square_mask(game, square, box):
    """Pixels of a square, plus the height of a piece."""
    x, y, w, h = box
    f, r = chess.square_file(square), chess.square_rank(square)
    q = cv2.perspectiveTransform(np.float32([[[r + b, f + a] for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]]), board_to_image(game))[0]
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.int32(np.r_[q, q - [0, 22]] - [x, y])), 1)
    return m > 0


def hand_interval(clip, mask, before, after):
    """First frame where the square leaves its old look, first frame where it has its new look for good."""
    m = mask & (np.abs(after - before).max(2) > 35)
    if m.sum() < 40:
        return None
    change = np.abs(after[m] - before[m]).mean()
    old = np.abs(clip[:, m] - before[m]).mean((1, 2)) < 0.3 * change
    new = np.abs(clip[:, m] - after[m]).mean((1, 2)) < 0.3 * change
    end = np.where(~new)[0][-1] + 1 if (~new).any() else 0
    start = np.where(old[:end])[0]
    return (start[-1] + 1, end) if len(start) else None


def head(pose, frame, right, middle):
    """Mean position of the nose, eyes and ears of the player on one side."""
    r = pose(frame, verbose=False, conf=0.3)[0]
    best = None
    for k, b in zip(r.keypoints.xy.cpu().numpy(), r.boxes.xyxy.cpu().numpy()) if len(r.boxes) else []:
        pts = k[:5][k[:5, 0] > 0]
        if right == ((b[0] + b[2]) / 2 > middle) and len(pts) > 1 and (best is None or b[2] - b[0] > best[0]):
            best = (b[2] - b[0], pts.mean(0))
    return None if best is None else best[1]


def face(frame, xy, size=200):
    x, y = np.int32(xy)
    pad = cv2.copyMakeBorder(frame, 130, 130, 130, 130, cv2.BORDER_CONSTANT)
    return pad[y + 130 - size // 2:y + 130 + size // 2, x + 130 - size // 2:x + 130 + size // 2]


def find(game, pose, only=None):
    times, rows = json.load(open(f"work/times_{game:02d}.json")), []
    c = corners(game)
    box = (*(int(v) // 2 * 2 for v in c.min(0) - [80, 110]), 640, 400)
    for ply, (uci, t) in enumerate(zip(GAMES[str(game)]["moves"], times), 1):
        if t is None or (only and ply not in only):
            continue
        move, black = chess.Move.from_uci(uci), ply % 2 == 0
        for lead in (14, 36):                              # the broadcast board can lag by up to 30 s
            if t < lead + 6:
                continue
            clip = frames(game, t - lead, lead + 6, box).astype(np.int16)
            if len(clip) < (lead + 6) * FPS - 10:
                continue
            before, after = np.median(clip[:40], 0), np.median(clip[-25:], 0)
            found = []
            for event, square in (("take", move.from_square), ("place", move.to_square)):
                i = hand_interval(clip, square_mask(game, square, box), before, after)
                if i is None or i[1] - i[0] > 15 or i[1] < FPS or i[1] > lead * FPS:
                    continue
                when = t - lead + i[event == "place"] / FPS
                view = frames(game, when - 0.6, 0.8, (0, 0, 1440, 900))
                xy = head(pose, view[6], black, c.mean(0)[0]) if len(view) > 6 else None
                if xy is None:
                    continue
                cv2.imwrite(f"work/faces/g{game:02d}_{ply:03d}_{event}.jpg", np.hstack([face(view[k], xy) for k in (3, 5, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 96])
                hx, hy = (xy - c.mean(0)) / 100
                found.append(dict(game=game, ply=ply, player=player(game, ply), side="black" if black else "white", event=event,
                                  square=chess.square_name(square), video_time=round(when, 1), head_x=round(-hx if black else hx, 4), head_y=round(hy, 4)))
            if found:
                rows += found
                break
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from ultralytics import YOLO
    Path("work/faces").mkdir(parents=True, exist_ok=True)
    pose = YOLO("yolov8n-pose.pt")
    d = pd.concat([find(int(g), pose) for g in sys.argv[1:]])
    d.to_csv("work/touches.csv", index=False)
    print(len(d), "touches")
