"""Draw the README figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw

from board import centre, same_side
from calibrate import stretch
from video import DARK, LIGHT, Moment, paint, wood as wood_board

INK, SOFT = "#191919", "#666666"
BLUE, GREY, PURPLE = "#257de0", "#666666", "#8a63d2"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#bbbbbb", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4",
    "axes.axisbelow": True, "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "ytick.left": False,
    "text.color": INK, "lines.linewidth": 2.2, "axes.titlelocation": "left", "axes.titleweight": 600, "savefig.dpi": 150})


def wood(ax):
    ax.imshow(np.array([[DARK if (r + f) % 2 == 0 else LIGHT for f in range(8)] for r in range(8)]) / 255, extent=(0, 8, 0, 8), origin="lower")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.axis("off")


def heat(ax, points, spread):
    y, x = np.mgrid[0:8:160j, 0:8:160j]
    level = np.exp(-((x[..., None] - points[:, 0]) ** 2 + (y[..., None] - points[:, 1]) ** 2) / 2 / spread ** 2).sum(-1)
    level /= level.max()
    rgba = plt.cm.plasma(level)
    rgba[..., 3] = np.clip((level - 0.2) * 2, 0, 0.92)
    ax.imshow(rgba, extent=(0, 8, 0, 8), origin="lower", interpolation="bilinear")


def touches():
    """True and calibrated squares of all touches, both players seen from below."""
    d = pd.read_csv("results/touches.csv").merge(pd.read_csv("data/touches.csv")[["game", "ply", "event", "side"]], on=["game", "ply", "event"])
    black = (d.side == "black").to_numpy()
    true = np.array([centre(s) for s in d.square])
    true[:, 1] = same_side(true[:, 1], black)
    gaze, raw = np.empty_like(true), np.c_[d.gaze_file, same_side(d.gaze_rank, black)]
    for g in d.game.unique():
        gaze[d.game == g] = stretch(raw[d.game != g], true[d.game != g])(raw[d.game == g])
    return true, gaze


def calibration_points():
    true, _ = touches()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    wood(ax)
    p = true + rng.uniform(-0.36, 0.36, true.shape)
    ax.scatter(p[:, 0], p[:, 1], s=15, color=BLUE, edgecolors="white", linewidths=0.6)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig("media/calibration_points.png")


def calibration_curve():
    d, none = pd.read_csv("results/calibration_curve.csv"), json.load(open("results/metrics.json"))["No image"]["mean_error"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.axhline(none, color=GREY, lw=2)
    ax.text(1300, none + 0.04, "No image", ha="right", color=INK)
    ax.plot(d.touches, d.error, color=BLUE, marker="o")
    ax.set_xscale("log")
    ax.set_xticks([10, 100, 1300], ["10", "100", "1,300"])
    ax.minorticks_off()
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("Touches used for the calibration")
    ax.set_ylabel("Average error, in squares")
    fig.savefig("media/calibration_curve.png", bbox_inches="tight")


def zones():
    true, gaze = touches()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.35))
    for row, (r0, r1) in enumerate(((3, 8), (0, 3))):
        for k in range(4):
            ax, inside = axes[row, k], (true[:, 0] > 2 * k) & (true[:, 0] < 2 * k + 2) & (true[:, 1] > r0) & (true[:, 1] < r1)
            wood(ax)
            heat(ax, gaze[inside], 0.7)
            ax.add_patch(Rectangle((2 * k + 0.06, r0 + 0.06), 1.88, r1 - r0 - 0.12, fill=False, ec=BLUE, lw=3.5))
            ax.set_title(f"{inside.sum()} touches", fontsize=11.5, fontweight=400, color=SOFT)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.95, 0.05, 0.12)
    fig.savefig("media/zones.png")


def prediction():
    d = pd.read_csv("results/prediction.csv").set_index("model").top1 * 100
    rows = [("Stockfish", "Stockfish alone", GREY), ("Stockfish + Maia-3", "Engines (Stockfish + Maia-3)", PURPLE),
            ("Stockfish + Maia-3 + gaze", "Engines + gaze", BLUE)]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for i, (k, name, c) in enumerate(rows):
        ax.barh(i, d[k], color=c, height=0.62)
        ax.text(d[k] + 0.8, i, f"{d[k]:.1f}%", va="center", fontweight=600 if k.endswith("gaze") else 400)
    ax.set_yticks(range(3), [r[1] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 64)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    fig.savefig("media/prediction.png", bbox_inches="tight")


def thinking_time():
    d = pd.read_csv("results/where_it_helps.csv").query("kind == 'time'").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(d.index, d.gain, color=BLUE, width=0.6)
    ax.errorbar(d.index, d.gain, yerr=[d.gain - d.low, d.high - d.gain], fmt="none", ecolor="#9a9a9a", elinewidth=1.6, capsize=4)
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.set_xticks(d.index, [f"{g}\n{n} moves" for g, n in zip(d.group, d.moves)], color=INK, fontsize=10.5)
    ax.set_ylim(-8, 14)
    ax.set_yticks(range(-5, 11, 5), [f"{v:+d}%" if v else "0" for v in range(-5, 11, 5)])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Change in the probability\nof the move played")
    fig.savefig("media/thinking_time.png", bbox_inches="tight")


def before_hand():
    d = pd.read_csv("results/before_hand.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(d.seconds_before, d.ahead * 100, color=BLUE, marker="o", label="Before the move")
    ax.plot(d.seconds_before, d.ahead_other * 100, color=GREY, marker="o", label="At another move")
    ax.set_xlim(8.3, 0.7)
    ax.set_xticks(d.seconds_before, [f"{s} s" for s in d.seconds_before])
    ax.set_ylim(30, 50)
    ax.set_yticks(range(30, 51, 5), [f"{v}%" for v in range(30, 51, 5)])
    ax.set_xlabel("Time before the hand touches the piece")
    ax.set_ylabel("Legal moves closer to the gaze\nthan the move played")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1), ncol=2)
    fig.savefig("media/before_hand.png", bbox_inches="tight")


def boards():
    """All the gaze of the last seconds before each move, on one board."""
    for f in sorted(Path("data/moments").glob("*.json")):
        m = Moment(f)
        img = paint(wood_board(), m.whole(), 0.88)
        img = img * (1 - m.pieces[1]) + m.pieces[0] * m.pieces[1]
        out = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        m.decorate(ImageDraw.Draw(out), 1)
        out.resize((560, 560), Image.LANCZOS).save(f"media/{f.stem}.png")


if __name__ == "__main__":
    calibration_points()
    calibration_curve()
    zones()
    prediction()
    thinking_time()
    before_hand()
    boards()
