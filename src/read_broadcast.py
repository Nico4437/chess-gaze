"""Read the small 2D board shown on the broadcast to date every move.

python src/read_broadcast.py 12        needs videos/g12_00.mp4, g12_01.mp4, ... (20 min each, 1080p, 10 fps)
"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np

from board import GAMES, SETUP


def occupancy(board):
    v = np.zeros(64, np.uint8)
    for s, p in board.piece_map().items():
        v[(7 - chess.square_rank(s)) * 8 + chess.square_file(s)] = 1 if p.color else 2
    return v


def read(video):
    """0 empty, 1 white, 2 black for the 64 squares, twice per second."""
    x, y, s = SETUP["inset_board"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vf",
                          f"fps=2,crop={s}:{s}:{x}:{y},scale=128:128:flags=area,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 8, 16, 8, 16).transpose(0, 1, 3, 2, 4)[..., 3:13, 3:13]
    f = f.reshape(len(f), 64, -1)
    return np.where((f > 240).mean(2) > 0.03, 1, np.where((f < 60).mean(2) > 0.12, 2, 0)).astype(np.uint8)


def move_times(game):
    seen = np.concatenate([read(v) for v in sorted(Path("videos").glob(f"g{game:02d}_*.mp4"))])
    board, start, times = chess.Board(), 0, []
    for uci in GAMES[str(game)]["moves"]:
        board.push(chess.Move.from_uci(uci))
        ok = (seen[start:] == occupancy(board)).all(1)
        ok = np.where(ok & np.r_[ok[1:], False])[0]       # stable for one second
        times.append((start + int(ok[0])) / 2 if len(ok) else None)
        start += int(ok[0]) if len(ok) else 0
    return times


if __name__ == "__main__":
    Path("work").mkdir(exist_ok=True)
    for g in map(int, sys.argv[1:]):
        t = move_times(g)
        json.dump(t, open(f"work/times_{g:02d}.json", "w"))
        print(f"game {g}: {sum(x is not None for x in t)} of {len(t)} moves dated")
