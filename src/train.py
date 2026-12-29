"""Learn the square from the face, and test each game with a model that never saw it."""
import json

import numpy as np
import pandas as pd

from board import centre, same_side

RIDGE, HEAD = 0.3, 0.5


def head_kernel(a, b):
    return np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / 2)


def load():
    """Touches, true squares seen from the player's side, and how much the faces and heads look alike."""
    d, k = pd.read_csv("data/touches.csv"), np.load("data/kernels.npz")
    y = np.array([centre(s) for s in d.square])
    y[:, 1] = same_side(y[:, 1], d.side == "black")
    h = d[["head_x", "head_y"]].to_numpy()
    h = (h - h.mean(0)) / h.std(0)
    return d, y, k["touches"].astype(float) + HEAD * head_kernel(h, h)


def solve(kernel, y, train, test):
    """kernel: one row per face to test, one column per touch."""
    m = y[train].mean(0)
    return m + kernel[1][np.ix_(test, train)] @ np.linalg.solve(kernel[0][np.ix_(train, train)] + RIDGE * np.eye(len(train)), y[train] - m)


def leave_one_game_out(kernel, y, game, tested, without=None):
    """Each game is read by a model trained on the other games. without: a game that no model may see."""
    out = np.full((len(tested), 2), np.nan)
    for g in np.unique(tested):
        test = np.where(tested == g)[0]
        out[test] = solve(kernel, y, np.where((game != g) & (game != without))[0], test)
    return out


def main():
    d, y, kernel = load()
    game, name = d.game.to_numpy(), d.player.to_numpy()
    guess = np.empty_like(y)                               # no image: the player's average square in the other games
    for g in np.unique(game):
        for p in np.unique(name):
            guess[(game == g) & (name == p)] = y[(game != g) & (name == p)].mean(0)
    p, metrics = leave_one_game_out((kernel, kernel), y, game, game), {}
    for name, q in (("No image", guess), ("Face", p)):
        e = np.hypot(*(q - y).T)
        metrics[name] = dict(mean_error=round(e.mean(), 3), median_error=round(float(np.median(e)), 3), touches=len(e))
        print(f"{name:10s} mean error {e.mean():.2f} squares, median {np.median(e):.2f}")
    d["gaze_file"], d["gaze_rank"] = p[:, 0].round(3), same_side(p[:, 1], d.side == "black").round(3)
    d[["game", "ply", "event", "square", "gaze_file", "gaze_rank"]].to_csv("results/touches.csv", index=False)
    json.dump(metrics, open("results/metrics.json", "w"), indent=1)

    rng, rows = np.random.default_rng(0), []
    for n in (10, 25, 50, 100, 200, 400, 800, 1300):       # error against the number of calibration touches
        e = []
        for _ in range(8):
            for g in np.unique(game):
                train, test = rng.choice(np.where(game != g)[0], n, replace=False), np.where(game == g)[0]
                e.append(np.hypot(*(solve((kernel, kernel), y, train, test) - y[test]).T))
        rows.append(dict(touches=n, error=round(float(np.mean(np.concatenate(e))), 3)))
    pd.DataFrame(rows).to_csv("results/calibration_curve.csv", index=False)


if __name__ == "__main__":
    main()
