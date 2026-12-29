"""Animate the gaze on the board before a move, next to the Stockfish lines.

python src/video.py                draws all the moments of data/moments
python src/video.py 12_54          draws one
"""
import json
import subprocess
import sys
from pathlib import Path

import chess
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from board import centre, player

W, H, PANEL, FPS, SPEED = 1400, 760, 640, 24, 2.4
S = H / 8                                                  # one square, in pixels
STOP = -1.0                                                # the hand starts to move: gaze is not used any more
INK, SOFT, LINE, BLUE, GREY = (25, 25, 25), (115, 115, 115), (226, 226, 226), (37, 125, 224), (170, 176, 184)
LIGHT, DARK = (236, 210, 169), (176, 127, 85)
PLASMA = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_PLASMA)[0, :, ::-1].astype(np.float32)
PIECES = str.maketrans("KQRBN", "♚♛♜♝♞")


def font(size, bold=False, symbols=False):
    names = ["DejaVuSans.ttf"] if symbols else ["Inter-SemiBold.otf" if bold else "Inter-Regular.otf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    names.append(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / names[-1]))      # always there, on every system
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


FONTS = {(s, b, p): font(s, b, p) for s in (17, 20, 22, 28, 30) for b in (False, True) for p in (False, True)}


def move_text(draw, x, y, san, size, bold, colour, show=True):
    for c in san:
        g = c.translate(PIECES)
        f = FONTS[size, bold, g != c]
        if show:
            draw.text((x, y), g, font=f, fill=colour, anchor="ls")
        x += draw.textlength(g, font=f)
    return x


def paint(rgb, level, strength):
    a = (np.clip((level - 0.2) * 2.2, 0, 1) ** 0.9 * strength)[..., None]
    return rgb * (1 - a) + PLASMA[(np.clip(level, 0, 1) * 255).astype(np.uint8)] * a


def wood():
    b = np.zeros((H, H, 3), np.float32)
    for r in range(8):
        for f in range(8):
            b[int(r * S):int((r + 1) * S), int(f * S):int((f + 1) * S)] = DARK if (r + f) % 2 else LIGHT
    return b


class Moment:
    def __init__(self, path):
        m = json.load(open(path))
        game, ply = map(int, Path(path).stem.split("_"))
        self.board, self.played, self.lines = chess.Board(m["fen"]), chess.Move.from_uci(m["played"]), m["lines"]
        self.flip = self.board.turn == chess.BLACK         # seen from the player's side
        self.title, self.san = f"{player(game, ply)}, game {game}, move {(ply + 1) // 2}", self.board.san(self.played)
        self.end, self.hidden = m["hand_down"], m["eyes_hidden"]
        track = np.array(m["track"])
        self.t, raw = track[:, 0], track[:, 1:]
        self.seen = np.array([not self.is_hidden(t) and t <= STOP + 0.01 for t in self.t])
        w = np.exp(-0.5 * ((self.t[:, None] - self.t) / 0.5) ** 2) * self.seen + 1e-9 * self.seen
        self.gaze = w @ raw / w.sum(1, keepdims=True)
        squares = np.array([[centre(x["move"][:2]), centre(x["move"][2:4])] for x in self.lines])
        step, total, self.share = float(np.median(np.diff(self.t))), np.zeros(len(self.lines)), []
        for p, ok in zip(raw, self.seen):                  # share of the gaze, with a memory of 5 s
            if ok:
                near = np.exp(-((squares - p) ** 2).sum(2) / 2 / 2.0 ** 2).sum(1) + 1e-6
                total = total * np.exp(-step / 5) + near / near.sum()
            self.share.append(total / max(total.sum(), 1e-9))
        self.share, self.step = np.array(self.share), step
        lifted, alone, after = self.board.copy(), chess.Board(None), self.board.copy()
        alone.set_piece_at(self.played.from_square, lifted.remove_piece_at(self.played.from_square))
        after.push(self.played)
        self.pieces, self.lifted, self.alone, self.after = map(self.draw_pieces, (self.board, lifted, alone, after))
        y, x = np.mgrid[0:H // 2, 0:H // 2] * 16 / H
        self.files, self.ranks = (8 - x, y) if self.flip else (x, 8 - y)

    def is_hidden(self, t):
        return any(a <= t <= b for a, b in self.hidden)

    def draw_pieces(self, board):
        out, sheet, n = Image.new("RGBA", (H, H)), Image.open("data/pieces.png"), int(S)
        for square, piece in board.piece_map().items():
            f, r = chess.square_file(square), chess.square_rank(square)
            x, y, k = 7 - f if self.flip else f, r if self.flip else 7 - r, piece.piece_type - 1
            out.paste(sheet.crop((k * n, n * (not piece.color), (k + 1) * n, n * (not piece.color) + n)), (x * n, y * n))
        a = np.array(out).astype(np.float32)
        return a[..., :3], a[..., 3:] / 255

    def pixel(self, file, rank):
        return np.array([(8 - file) * S, rank * S] if self.flip else [file * S, (8 - rank) * S])

    def at(self, t):
        return np.array([np.interp(t, self.t, self.gaze[:, k]) for k in (0, 1)])

    def whole(self, spread=0.7):
        """Heatmap of all the gaze before the move."""
        level = sum(np.exp(-((self.files - f) ** 2 + (self.ranks - r) ** 2) / 2 / spread ** 2) for f, r in self.gaze[self.seen])
        return cv2.resize((level / level.max()).astype(np.float32), (H, H), interpolation=cv2.INTER_CUBIC)

    def frame(self, t, landing=0.0):
        over = lambda img, p: img * (1 - p[1]) + p[0] * p[1]
        i = int(np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 1))
        hidden, active = self.is_hidden(t), t <= STOP and not self.is_hidden(t) and landing == 0
        level, total = np.zeros((H // 2, H // 2)), 0
        for j in range(max(0, i - round(5 / self.step)), i + 1):      # recent gaze fades in 2 s
            if self.seen[j]:
                w = np.exp((self.t[j] - min(t, STOP)) / 2)
                level += w * np.exp(-((self.files - self.gaze[j, 0]) ** 2 + (self.ranks - self.gaze[j, 1]) ** 2) / 2 / 0.85 ** 2)
                total += w
        level = cv2.resize(np.clip(level / max(total, 0.4 / self.step) * 1.25, 0, 1).astype(np.float32), (H, H), interpolation=cv2.INTER_CUBIC)
        if active:                                         # brightest where he looks now
            now = self.at(t)
            level = np.maximum(0.62 * level, cv2.resize(np.exp(-((self.files - now[0]) ** 2 + (self.ranks - now[1]) ** 2) / 2 / 0.75 ** 2).astype(np.float32), (H, H)))
        if landing >= 1:
            level = self.whole()
        img = paint(wood(), level, 0.88 * (1 if active or landing >= 1 else 0.35 if hidden else 0.75))
        if active:
            layer = Image.new("RGBA", (2 * H, 2 * H))
            d = ImageDraw.Draw(layer)
            trail = [u for u in np.arange(t - 5, t + 0.01, 0.1) if u >= self.t[0]]
            last = max([u for u in trail if self.is_hidden(u)], default=-99)
            pts = [tuple(self.pixel(*self.at(u)) * 2) for u in trail if u > last]
            for colour, a, b in (((255, 255, 255), 7, 17), (BLUE, 3, 9)):
                for k in range(len(pts) - 1):
                    u = (k + 1) / len(pts)
                    d.line([pts[k], pts[k + 1]], fill=colour + (int(40 + 215 * u),), width=int(a + (b - a) * u))
            top = np.array(layer.resize((H, H), Image.LANCZOS)).astype(np.float32)
            img = over(img, (top[..., :3], top[..., 3:] / 255))
        if landing <= 0:
            img = over(img, self.pieces)
        elif landing < 1:
            e = landing ** 2 * (3 - 2 * landing)
            dx, dy = (self.pixel(*centre(self.played.to_square)) - self.pixel(*centre(self.played.from_square))) * e
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            img = over(over(img, self.lifted), (cv2.warpAffine(self.alone[0], m, (H, H)), cv2.warpAffine(self.alone[1], m, (H, H))[..., None]))
        else:
            img = over(img, self.after)
        board = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        self.decorate(ImageDraw.Draw(board), landing)
        if active:
            x, y = self.pixel(*self.at(t))
            r, k = 28, 4
            ring = Image.new("RGBA", (2 * r * k, 2 * r * k))
            d = ImageDraw.Draw(ring)
            d.ellipse([3 * k, 3 * k, (2 * r - 3) * k, (2 * r - 3) * k], outline=(255, 255, 255, 255), width=6 * k)
            d.ellipse([6 * k, 6 * k, (2 * r - 6) * k, (2 * r - 6) * k], outline=BLUE + (255,), width=4 * k)
            ring = ring.resize((2 * r, 2 * r), Image.LANCZOS)
            board.paste(ring, (int(x - r), int(y - r)), ring)
        out = Image.new("RGB", (W, H), "white")
        out.paste(board, (PANEL, 0))
        self.panel(ImageDraw.Draw(out), t, i, landing, hidden)
        return np.array(out)

    def decorate(self, d, landing):
        for k in range(8):
            d.text(((k + 1) * S - 6, H - 5), "abcdefgh"[7 - k if self.flip else k], font=FONTS[17, True, False], fill=LIGHT if k % 2 == 0 else DARK, anchor="rs")
            d.text((6, k * S + 5), str(k + 1 if self.flip else 8 - k), font=FONTS[17, True, False], fill=DARK if k % 2 == 0 else LIGHT, anchor="lt")
        if landing >= 1:
            for s in (self.played.from_square, self.played.to_square):
                x, y = self.pixel(*centre(s)) - S / 2
                d.rounded_rectangle([x + 4, y + 4, x + S - 4, y + S - 4], 11, outline=BLUE, width=6)

    def panel(self, d, t, i, landing, hidden):
        share, left, right = self.share[i], 36, PANEL - 30
        d.text((left, 58), self.title, font=FONTS[28, True, False], fill=INK, anchor="ls")
        if t > STOP or landing > 0:
            w = move_text(d, 0, 0, self.san, 28, True, BLUE, show=False)
            if landing > 0:
                move_text(d, right - w, 58, self.san, 28, True, BLUE)
                d.text((right - w - 9, 58), "plays", font=FONTS[20, False, False], fill=SOFT, anchor="rs")
        else:
            d.text((right, 58), "eyes hidden" if hidden else f"{max(1, round(-t))} s before", font=FONTS[20, hidden, False], fill=INK if hidden else SOFT, anchor="rs")
        played = next((k for k, x in enumerate(self.lines) if x["move"] == self.played.uci()), None)
        done = landing >= 1 and played is not None
        order = ["1st", "2nd", "3rd", "4th", "5th"]
        d.text((left, 104), f"Stockfish: {order[played]} choice" if done else "Stockfish", font=FONTS[20, done, False], fill=INK if done else SOFT, anchor="ls")
        d.text((right, 104), f"gaze: {order[int((share > share[played]).sum())]} choice" if done else "share of his gaze", font=FONTS[20, done, False], fill=BLUE if done else SOFT, anchor="rs")
        x_of = lambda u: 330 + (u - self.t[0]) / (STOP - self.t[0]) * 170
        for k, line in enumerate(self.lines):
            y = 130 + k * 124
            on, cp = (k == played) if done else (k == share.argmax()), line["cp"]
            d.line([left, y, right, y], fill=LINE)
            d.rounded_rectangle([left, y + 34, left + 84, y + 76], 6, fill=(38, 36, 33) if cp < 0 else (246, 246, 246), outline=(38, 36, 33))
            d.text((left + 42, y + 55), f"{cp / 100:+.2f}", font=FONTS[22, True, False], fill="white" if cp < 0 else INK, anchor="mm")
            move_text(d, left + 104, y + 58, line["san"][0], 28, True, BLUE if on else INK)
            x = left + 104
            for m in line["san"][1:4]:
                x = move_text(d, x, y + 88, m, 17, False, SOFT) + 9
            j = min(i, int(np.where(self.t <= STOP + 0.01)[0][-1]))
            d.line([330, y + 92, 500, y + 92], fill=LINE)
            if j > 5:
                p = [(x_of(self.t[c]), y + 92 - min(self.share[c, k], 0.8) / 0.8 * 74) for c in range(5, j + 1)]
                d.line(p, fill=BLUE if on else GREY, width=4 if on else 3, joint="curve")
                d.ellipse([p[-1][0] - 5, p[-1][1] - 5, p[-1][0] + 5, p[-1][1] + 5], fill=BLUE if on else GREY)
            if share.sum() > 0:
                d.text((right, y + 66), f"{share[k] * 100:.0f}%", font=FONTS[30, True, False], fill=BLUE if on else INK, anchor="rs")


def film(path):
    m, name = Moment(path), Path(path).stem
    out = f"media/{name}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for t in np.arange(m.t[0], m.end, SPEED / FPS):
        ff.stdin.write(m.frame(t).tobytes())
    for k in range(18):
        ff.stdin.write(m.frame(m.end, (k + 1) / 18 * 0.999).tobytes())
    ff.stdin.write(m.frame(m.end, 1).tobytes() * (3 * FPS))
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-vf", "fps=12,scale=840:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    out.replace(".mp4", ".gif")], check=True)


if __name__ == "__main__":
    for f in [f"data/moments/{a}.json" for a in sys.argv[1:]] or sorted(Path("data/moments").glob("*.json")):
        film(f)
        print(f)
