"""Find the board in the video of a new game, from a game where its corners are known.

python src/corners.py 1 11        corners of game 1 from those of game 11, writes data/broadcast.json and work/corners_01.jpg
The camera hardly moves between games. Look at the picture: the green lines must follow the squares.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from board import SETUP, corners
from touches import frames


def view(game):
    """Median of nine images over the game: hands and heads disappear."""
    return np.median([frames(game, t, 0.1, (0, 0, 1440, 900))[0] for t in range(1300, 6200, 600)], 0).astype(np.uint8)


def around(shape, c, grow):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.int32(c.mean(0) + (c - c.mean(0)) * grow), 255)
    return m


def find(new, known):
    a, b, c = view(known), view(new), corners(known)
    sift = cv2.SIFT_create(4000, contrastThreshold=0.01)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), around(a.shape[:2], c, 1.3))
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), around(b.shape[:2], c, 1.6))
    pairs = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    h, good = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in pairs]), np.float32([kb[m.trainIdx].pt for m in pairs]), cv2.RANSAC, 2.0)
    print(f"{int(good.sum())} common points out of {len(pairs)}")
    return cv2.perspectiveTransform(c[None], h)[0], b


if __name__ == "__main__":
    new, known = map(int, sys.argv[1:3])
    found, img = find(new, known)
    t = cv2.getPerspectiveTransform(np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]), np.float32(found))
    for k in range(9):
        for line in ([[k, 0], [k, 8]], [[0, k], [8, k]]):
            p = cv2.perspectiveTransform(np.float32([line]), t)[0]
            cv2.line(img, *(tuple(map(int, q)) for q in p), (0, 255, 0), 1)
    Path("work").mkdir(exist_ok=True)
    cv2.imwrite(f"work/corners_{new:02d}.jpg", img)
    if str(new) in SETUP["board_corners"]:
        print("already known, distance in pixels:", np.hypot(*(found - corners(new)).T).round(1), "- nothing written")
    else:
        SETUP["board_corners"][str(new)] = [[round(float(v), 1) for v in p] for p in found]
        json.dump(SETUP, open("data/broadcast.json", "w"), indent=1)
        print("written:", SETUP["board_corners"][str(new)])
