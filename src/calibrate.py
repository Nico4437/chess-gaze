"""Calibrate the gaze, as an eye tracker does, but with the pieces the players touch.

1. The model shrinks the board: a straight line, fitted on the touches, stretches it back.
2. A player sits differently when he thinks: a shift per player and colour, fitted on his moves, corrects it.
Both use the other games only.
"""
import json

import numpy as np
import pandas as pd

from board import GAMES, centre, player, same_side


def fit(raw, true):
    a = np.linalg.lstsq(np.c_[np.ones(len(true)), true], raw, rcond=None)[0]
    return a[0], np.linalg.inv(a[1:])


def stretch(raw, true):
    """Line that turns the model output into board coordinates."""
    zero, back = fit(raw, true)
    return lambda p: (p - zero) @ back


def moves_of(d):
    """Side, player and target (middle of the start and end squares) of each move, seen from the player's side."""
    side = (d.ply % 2 == 0).to_numpy()
    played = [GAMES[str(g)]["moves"][k - 1] for g, k in zip(d.game, d.ply)]
    target = np.array([(centre(m[:2]) + centre(m[2:4])) / 2 for m in played])
    target[:, 1] = same_side(target[:, 1], side)
    return side, np.array([f"{player(g, k)} {k % 2}" for g, k in zip(d.game, d.ply)]), target


def leave_one_game_out(raw, true, game, d, p):
    """Calibrated gaze: the line and the shift of each game come from the other games."""
    side, who, target = moves_of(d)
    out = np.empty_like(p)
    for g in d.game.unique():
        line = stretch(raw[game != g], true[game != g])
        for w in np.unique(who):
            here, other = (d.game == g) & (who == w), (d.game != g) & (who == w)
            out[here] = line(p[here]) - (line(p[other]) - target[other]).mean(0)
    d = d[["game", "ply", "seconds_before"]].copy()
    d["gaze_file"], d["gaze_rank"] = out[:, 0].round(3), same_side(out[:, 1], side).round(3)
    return d


def final(raw, true, d, p):
    """One calibration for a new video."""
    _, who, target = moves_of(d)
    zero, back = fit(raw, true)
    return dict(zero=zero.tolist(), back=back.tolist(), shift={w: ((p[who == w] - zero) @ back - target[who == w]).mean(0).round(4).tolist() for w in np.unique(who)})


def main():
    t = pd.read_csv("results/touches.csv").merge(pd.read_csv("data/touches.csv")[["game", "ply", "event", "side"]], on=["game", "ply", "event"])
    black = (t.side == "black").to_numpy()
    true = np.array([centre(s) for s in t.square])
    true[:, 1] = same_side(true[:, 1], black)
    raw = np.c_[t.gaze_file, same_side(t.gaze_rank, black)]
    d = pd.read_csv("data/before_hand.csv")
    d = d[~d.hand_over_board].reset_index(drop=True)       # no hand over the board
    p = np.c_[d.gaze_file, same_side(d.gaze_rank, d.ply % 2 == 0)]
    leave_one_game_out(raw, true, t.game, d, p).to_csv("results/gaze.csv", index=False)
    json.dump(final(raw, true, d, p), open("models/calibration.json", "w"), indent=1)
    print(len(d), "gaze points calibrated")


if __name__ == "__main__":
    main()
