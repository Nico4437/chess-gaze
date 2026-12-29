"""How much does the gaze help to find the next move?

Each legal move gets a score: Stockfish evaluation, Maia-3 probability (a model of human moves) and distance to the gaze.
The weight of each one is learned on the other games. The control uses the same player's gaze at another move.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from board import GAMES, centre, player

SPREAD, DRAWS = 2.0, 20
MODELS = {"Gaze": "g", "Stockfish": "s", "Maia-3": "m", "Stockfish + gaze": "sg", "Stockfish + Maia-3": "sm", "Stockfish + Maia-3 + gaze": "smg"}


def closeness(gaze, squares):
    """High when the gaze is near the start or the end square of a move."""
    near = lambda s: -((s - gaze[:, None]) ** 2).sum(2) / 2 / SPREAD ** 2
    return np.logaddexp(near(squares[:, :2]), near(squares[:, 2:]))


def load(gaze_table=None):
    engines, moves = json.load(open("data/engines.json")), []
    for (g, k), part in (pd.read_csv("results/gaze.csv") if gaze_table is None else gaze_table).groupby(["game", "ply"]):
        e, played = engines.get(f"{g}_{k}"), GAMES[str(g)]["moves"][k - 1]
        if e is None or played not in e["maia"]:
            continue
        legal, sign = list(e["maia"]), 1 if k % 2 else -1
        cp = {m: np.clip(sign * v, -1000, 1000) for m, v in e["stockfish"]}
        loss = {m: (max(cp.values()) - v) / 100 for m, v in cp.items()}
        order = {m: i for i, (m, _) in enumerate(e["stockfish"])}
        squares = np.array([np.r_[centre(m[:2]), centre(m[2:4])] for m in legal])
        gaze = part[["gaze_file", "gaze_rank"]].to_numpy()
        moves.append(dict(
            game=g, ply=k, who=(player(g, k), k % 2), think=e["think"], played=legal.index(played), gaze=gaze, squares=squares,
            seconds=part.seconds_before.to_numpy(), gap=sorted(loss.values())[1] if len(loss) > 1 else 9,
            order=np.array([order.get(m, 9) for m in legal]),
            s=np.array([[-min(loss.get(m, max(loss.values()) + 0.3), 3), -float(m not in loss)] for m in legal]),
            m=np.log(np.array(list(e["maia"].values())) + 1e-5)[:, None], g=closeness(gaze, squares).mean(0)[:, None]))
    return moves


def learn(x, played):
    """Weights that make the moves really played as likely as possible."""
    def loss(w):
        value, grad = 0, np.zeros(len(w))
        for a, k in zip(x, played):
            u = a @ w
            p = np.exp(u - u.max())
            p /= p.sum()
            value -= np.log(p[k] + 1e-300)
            grad += p @ a - a[k]
        return value / len(x) + 1e-3 * w @ w, grad / len(x) + 2e-3 * w
    return minimize(loss, np.full(x[0].shape[1], 0.5), jac=True, method="L-BFGS-B").x


def evaluate(moves, parts, gaze=None):
    """Rank and probability of the move played, each game with weights learned on the others."""
    x = [np.hstack([(gaze[i] if gaze is not None and p == "g" else d[p]) for p in parts]) for i, d in enumerate(moves)]
    game, rank, logp = np.array([d["game"] for d in moves]), np.zeros(len(moves)), np.zeros(len(moves))
    for g in np.unique(game):
        train = np.where(game != g)[0]
        w = learn([x[i] for i in train], [moves[i]["played"] for i in train])
        for i in np.where(game == g)[0]:
            u, k = x[i] @ w, moves[i]["played"]
            tie = u - 1e-7 * moves[i]["order"] if "s" in parts else u      # equal evaluations: keep the order of Stockfish
            rank[i], logp[i] = (tie > tie[k]).sum(), u[k] - np.logaddexp.reduce(u)
    return rank, logp


def interval(x, rng):
    return np.percentile(x[rng.integers(0, len(x), (4000, len(x)))].mean(1), [2.5, 97.5])


def swapped(moves, rng):
    """Gaze of the same player, with the same colour, at another move."""
    out = []
    for i, d in enumerate(moves):
        pool = [j for j, e in enumerate(moves) if e["who"] == d["who"] and j != i]
        out.append(closeness(moves[pool[rng.integers(len(pool))]]["gaze"], d["squares"]).mean(0)[:, None])
    return out


def main():
    moves, rng = load(), np.random.default_rng(0)
    r = {n: evaluate(moves, p) for n, p in MODELS.items()}
    table = pd.DataFrame([dict(model=n, moves=len(moves), top1=(a < 1).mean(), top3=(a < 3).mean(), log_loss=-b.mean()) for n, (a, b) in r.items()])
    c = [evaluate(moves, "smg", swapped(moves, rng)) for _ in range(DRAWS)]
    table.loc[len(table)] = ["Stockfish + Maia-3 + gaze of another move", len(moves), np.mean([(a < 1).mean() for a, _ in c]), np.mean([(a < 3).mean() for a, _ in c]), -np.mean([b.mean() for _, b in c])]
    table.round(4).to_csv("results/prediction.csv", index=False)
    print(table.round(3).to_string(index=False))
    for a, b in (("Stockfish", "Stockfish + gaze"), ("Stockfish + Maia-3", "Stockfish + Maia-3 + gaze")):
        x, y = r[a][0] < 1, r[b][0] < 1
        print(f"{b}: found {100 * (y.mean() - x.mean()):+.1f} points, 95% interval", (100 * interval(y.astype(float) - x, rng)).round(1), "| fixed", (y & ~x).sum(), "broken", (x & ~y).sum())

    think, gap = np.array([d["think"] if d["think"] is not None else np.nan for d in moves]), np.array([d["gap"] for d in moves])
    without, with_gaze = r["Stockfish + Maia-3"], r["Stockfish + Maia-3 + gaze"]
    gain, rows = with_gaze[1] - without[1], []
    groups = [("time", "Under 15 s", think < 15), ("time", "15 s to 1 min", (think >= 15) & (think < 60)), ("time", "1 to 5 min", (think >= 60) & (think < 300)), ("time", "Over 5 min", think >= 300),
              ("choice", "Open choice", gap <= 0.1), ("choice", "Slight preference", (gap > 0.1) & (gap <= 0.3)), ("choice", "Clear best move", gap > 0.3)]
    for kind, name, s in groups:
        low, high = interval(gain[s], rng)
        rows.append(dict(kind=kind, group=name, moves=s.sum(), gain=100 * (np.exp(gain[s].mean()) - 1), low=100 * (np.exp(low) - 1), high=100 * (np.exp(high) - 1),
                         engines=(without[0][s] < 1).mean(), engines_gaze=(with_gaze[0][s] < 1).mean()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).round(4).to_csv("results/where_it_helps.csv", index=False)

    rows = []                                              # gaze alone, by time before the hand
    for s in (8, 5, 3, 2, 1):
        items = [(d, d["gaze"][d["seconds"] == s]) for d in moves if (d["seconds"] == s).any()]
        place = lambda d, z: (closeness(z, d["squares"])[0] > closeness(z, d["squares"])[0][d["played"]]).mean()
        other = []
        for _ in range(100):
            for i, (d, _z) in enumerate(items):
                pool = [j for j, (e, _q) in enumerate(items) if e["who"] == d["who"] and j != i]
                other.append(place(d, items[pool[rng.integers(len(pool))]][1]))
        rows.append(dict(seconds_before=s, moves=len(items), ahead=np.mean([place(d, z) for d, z in items]), ahead_other=np.mean(other)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).round(4).to_csv("results/before_hand.csv", index=False)


if __name__ == "__main__":
    main()
