"""Follow the gaze in the seconds before a move, on your own copy of the video.

python src/track.py 12 54        game 12, ply 54, writes data/moments/12_54.json (needs Stockfish)
Uses models/gaze_without_12.npz and models/without_12.json, which never saw the game: python src/export.py 12 makes them.
"""
import json
import shutil
import sys

import chess.engine
import numpy as np
import pandas as pd
from ultralytics import YOLO

from board import GAMES, corners, player, position, same_side
from eyes_visible import visible
from features import describe
from touches import FPS, face, frames
from train import HEAD, head_kernel

SECONDS, STEP = 20, 0.2


def head_and_eyes(pose, frame, right, middle):
    best = None
    r = pose(frame, verbose=False, conf=0.25)[0]
    for k, b in zip(r.keypoints.xy.cpu().numpy(), r.boxes.xyxy.cpu().numpy()) if len(r.boxes) else []:
        pts = k[:5][k[:5, 0] > 0]
        if right == ((b[0] + b[2]) / 2 > middle) and len(pts) > 1 and (best is None or b[2] - b[0] > best[0]):
            seen = [i for i in (1, 2) if k[i, 0] > 0]
            best = (b[2] - b[0], pts.mean(0), k[seen].mean(0) if seen else k[0])
    return best and best[1:]


def gaze(net, cal, faces, heads, black, who):
    """Calibrated gaze on the board."""
    x = (faces.reshape(len(faces), -1) - net["mean"]) / net["std"]
    h = (np.array(heads) - net["head_mean"]) / net["head_std"]
    p = net["centre"] + x @ net["face"] + HEAD * head_kernel(h, net["heads"]) @ net["head"]
    p = (p - cal["zero"]) @ np.array(cal["back"]) - cal["shift"][who]
    return np.clip(np.c_[p[:, 0], same_side(p[:, 1], black)], 0.15, 7.85)


def intervals(times, seen):
    """Periods when the eyes cannot be read. A single image that disagrees with its neighbours is ignored."""
    seen = seen.copy()
    for i in range(1, len(seen) - 1):
        if seen[i - 1] == seen[i + 1] != seen[i]:
            seen[i] = seen[i - 1]
    out = []
    for i in np.where(~seen)[0]:
        if out and i and not seen[i - 1]:
            out[-1][1] = round(times[i] + STEP / 2, 2)
        else:
            out.append([round(times[i] - STEP / 2, 2), round(times[i] + STEP / 2, 2)])
    return out


def main(game, ply):
    d = pd.read_csv("data/touches.csv").query("game == @game").set_index(["ply", "event"]).video_time
    take, place = d[ply, "take"], d[ply, "place"]
    start = take - SECONDS
    if (ply - 1, "place") in d:                            # not before the opponent has played
        start = round(min(max(start, d[ply - 1, "place"] + 1.8), take - 1), 1)
    black, middle = ply % 2 == 0, corners(game).mean(0)
    pose, net, cal = YOLO("yolov8n-pose.pt"), np.load(f"models/gaze_without_{game}.npz"), json.load(open(f"models/without_{game}.json"))
    crops, heads, eyes, times = [], [], [], []
    for i, f in enumerate(frames(game, start, place - start, (0, 0, 1440, 900))[::round(STEP * FPS)]):
        found = head_and_eyes(pose, f, black, middle[0])
        crop = face(f, found[0]) if found else None
        if crop is None or crop.shape != (200, 200, 3):
            continue
        h = (found[0] - middle) / 100
        crops.append(crop[:, ::-1] if black else crop)
        heads.append([-h[0] if black else h[0], h[1]])
        eyes.append(found[1].round(1).tolist())
        times.append(round(start - take + i * STEP, 1))
    faces = np.concatenate([describe(crops[i:i + 8]) for i in range(0, len(crops), 8)])
    points, board = gaze(net, cal, faces, heads, black, f"{player(game, ply)} {ply % 2}"), position(game, ply)
    engine = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish") or "/usr/games/stockfish")
    lines = []
    for x in engine.analyse(board, chess.engine.Limit(time=20), multipv=5):
        b, san = board.copy(), []
        for m in x["pv"][:5]:
            san.append(b.san(m))
            b.push(m)
        lines.append(dict(move=x["pv"][0].uci(), san=san, cp=x["score"].white().score(mate_score=10000)))
    engine.quit()
    json.dump(dict(fen=board.fen(), played=GAMES[str(game)]["moves"][ply - 1], take=float(take), hand_down=round(place - take, 1),
                   eyes_hidden=intervals(times, visible(faces, np.load("models/eyes_visible.npz"))), lines=lines, eyes=eyes,
                   track=[[t, *map(float, p.round(2))] for t, p in zip(times, points)]), open(f"data/moments/{game}_{ply}.json", "w"), separators=(",", ":"))
    print(f"{game}_{ply}: {len(times)} gazes")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
