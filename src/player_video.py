"""Videos with the player, his line of sight, the board and the prediction. Needs the match in videos/.

python src/player_video.py 12_52                 the seconds before a move, 2.4 times faster
python src/player_video.py live 13_122_124       replay of live.py at real speed, results shown when they were ready
"""
import json
import subprocess
import sys

import chess
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from board import GAMES, board_to_image, player, position
from sight import draw_sight, layer
from touches import SEGMENT, frames
from video import BLUE, FONTS, GREY, INK, LINE, SOFT, STOP, Moment, move_text, paint, wood

W, H, PW, PH, B = 1540, 900, 640, 440, 760                 # video, photo, and board as drawn before it is enlarged
ZOOM = PW / 1005
LATE = 0.4                                                 # live: seconds between the image and its display
SPOT = 0.75                                                # radius of the bright zone, in squares


class Camera:
    """Photo framed on one player, with the heatmap and the line of sight."""
    def __init__(self, game, black):
        self.x, self.y, self.to_image = (400 if black else 20), 150, board_to_image(game)
        self.a = np.float64([[ZOOM, 0, -self.x * ZOOM], [0, PH / 691, -self.y * PH / 691], [0, 0, 1]])
        n = B // 2
        self.flat = self.a @ self.to_image @ np.float64([[0, -8 / n, 8], [8 / n, 0, 0], [0, 0, 1]])
        self.mask = cv2.GaussianBlur(cv2.warpPerspective(np.ones((n, n), np.float32), self.flat, (PW, PH)), (0, 0), 2)

    def place(self, file, rank):
        """A point of the board, in pixels of the photo."""
        p = self.to_image @ np.array([rank, file, np.ones_like(file)], float)
        p = self.a @ (p / p[2])
        return (p[:2] / p[2]).T

    def spot(self, gaze):
        """The zone looked at, brightest exactly where the line of sight lands."""
        y, x = np.mgrid[0:B // 2, 0:B // 2] * 16 / B
        return np.exp(-((x - gaze[0]) ** 2 + (8 - y - gaze[1]) ** 2) / 2 / SPOT ** 2)

    def draw(self, frame, gaze, eyes, black, style="glow", phase=0.0):
        img = cv2.warpPerspective(frame, self.a, (PW, PH), flags=cv2.INTER_AREA)[..., ::-1].astype(np.float32)
        img = 0.95 * (0.75 * img + 0.25 * img.mean(2, keepdims=True))
        if gaze is not None:
            img = paint(img, cv2.warpPerspective(self.spot(gaze).astype(np.float32), self.flat, (PW, PH)) * self.mask, 0.8)
            u = np.linspace(0, 2 * np.pi, 60)
            zone = self.place(gaze[0] + SPOT * np.cos(u), gaze[1] + SPOT * np.sin(u))
            eye = self.a @ [eyes[0] + (-6 if black else 6), eyes[1], 1]
            img = draw_sight(img, eye[:2], self.place(np.array(gaze[0]), np.array(gaze[1])), zone, style, phase)
        return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def badge(img, text):
    d = ImageDraw.Draw(img)
    w = d.textlength(text, font=FONTS[20, True, False])
    d.rounded_rectangle([18, PH - 54, 44 + w, PH - 18], 8, fill=INK)
    d.text((31 + w / 2, PH - 36), text, font=FONTS[20, True, False], fill="white", anchor="mm")


def compose(photo, board, title, note, heads, rows, foot=None):
    """rows: (evaluation or percentage, moves, curve, value, highlighted)."""
    out = Image.new("RGB", (W, H), "white")
    out.paste(photo, (0, 0))
    out.paste(board.resize((H, H), Image.LANCZOS), (PW, 0))
    d = ImageDraw.Draw(out)
    d.text((28, PH + 42), title, font=FONTS[28, True, False], fill=INK, anchor="ls")
    if isinstance(note, tuple):
        w = move_text(d, 0, 0, note[1], 28, True, BLUE, show=False)
        move_text(d, 612 - w, PH + 42, note[1], 28, True, BLUE)
        d.text((612 - w - 9, PH + 42), note[0], font=FONTS[20, False, False], fill=SOFT, anchor="rs")
    else:
        d.text((612, PH + 42), note, font=FONTS[20, False, False], fill=SOFT, anchor="rs")
    d.text((28, PH + 74), heads[0], font=FONTS[17, False, False], fill=SOFT, anchor="ls")
    d.text((612, PH + 74), heads[1], font=FONTS[17, False, False], fill=SOFT, anchor="rs")
    step = 66 if foot else 73
    for k, (left, moves, curve, value, on) in enumerate(rows):
        y = PH + 88 + k * step
        d.line([28, y, 612, y], fill=LINE)
        dark = isinstance(left, int) and left < 0
        d.rounded_rectangle([28, y + 15, 100, y + 51], 5, fill=(38, 36, 33) if dark else (246, 246, 246), outline=(38, 36, 33) if isinstance(left, int) else LINE)
        d.text((64, y + 33), f"{left / 100:+.2f}" if isinstance(left, int) else left, font=FONTS[20, True, False], fill="white" if dark else INK, anchor="mm")
        move_text(d, 118, y + (34 if moves[1:] else 43), moves[0], 28, True, BLUE if on else INK)
        x = 118
        for m in moves[1:4]:
            x = move_text(d, x, y + 57, m, 17, False, SOFT) + 8
        d.line([290, y + 57, 505, y + 57], fill=LINE)
        if len(curve) > 1:
            p = [(290 + 215 * a, y + 57 - min(b, 0.8) / 0.8 * 48) for a, b in curve]
            d.line(p, fill=BLUE if on else GREY, width=4 if on else 3, joint="curve")
            d.ellipse([p[-1][0] - 4, p[-1][1] - 4, p[-1][0] + 4, p[-1][1] + 4], fill=BLUE if on else GREY)
        if value is not None:
            d.text((612, y + 45), f"{value * 100:.0f}%", font=FONTS[30, True, False], fill=BLUE if on else INK, anchor="rs")
    if foot:
        d.line([28, H - 42, 612, H - 42], fill=LINE)
        d.text((28, H - 16), foot, font=FONTS[17, True, False], fill=INK, anchor="ls")
    return np.array(out)


def writer(path, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def moment_scene(name):
    m, j = Moment(f"data/moments/{name}.json"), json.load(open(f"data/moments/{name}.json"))
    game, black = int(name.split("_")[0]), m.flip
    cam, eyes = Camera(game, black), np.array(j["eyes"])
    clip = frames(game, round(j["take"] + m.t[0], 1), m.end - m.t[0] + 0.3, (0, 0, 1440, 900))
    best = next((k for k, x in enumerate(m.lines) if x["move"] == m.played.uci()), None)

    def picture(t, landing=0.0, photo_only=False, style="glow"):
        i = int(np.clip(np.searchsorted(m.t, t, "right") - 1, 0, len(m.t) - 1))
        active = t <= STOP and not m.is_hidden(t) and landing == 0
        e = np.array([np.interp(t, m.t, eyes[:, k]) for k in (0, 1)])
        photo = cam.draw(clip[int(np.clip(round((t - m.t[0]) * 10), 0, len(clip) - 1))], m.at(t) if active else None, e, black, style, t)
        if m.is_hidden(t) and landing == 0:
            badge(photo, "eyes hidden")
        if photo_only:
            return photo
        board = Image.fromarray(m.frame(t, landing)[:, 640:])
        note = ("plays", m.san) if landing > 0 else f"{max(1, round(-t))} s before"
        last = np.where(m.t <= STOP + 0.01)[0][-1]
        rows = [(x["cp"], x["san"], [((m.t[c] - m.t[0]) / (STOP - m.t[0]), m.share[c, k]) for c in range(5, min(i, last) + 1)], m.share[i][k],
                 (k == best) if landing >= 1 and best is not None else k == m.share[i].argmax()) for k, x in enumerate(m.lines)]
        return compose(photo, board, m.title, note, ("Stockfish", "share of his gaze"), rows)

    return m, picture


def moment_picture(name, t):
    return moment_scene(name)[1](t, photo_only=True)


def moment(name):
    m, picture = moment_scene(name)
    out = f"media/player_{name}.mp4"
    ff = writer(out, 24)
    for t in np.arange(m.t[0], m.end, 0.1):
        ff.stdin.write(picture(t).tobytes())
    for k in range(18):
        ff.stdin.write(picture(m.end, (k + 1) / 18 * 0.999).tobytes())
    ff.stdin.write(picture(m.end, 1).tobytes() * 60)
    ff.stdin.close()
    ff.wait()
    print(out)


class Live:
    """Everything known at each instant of the live run, and nothing more."""
    def __init__(self, name):
        j = json.load(open(f"data/live/{name}.json"))
        self.game, self.begin, self.end, self.rows = j["game"], j["begin"], j["end"], j["rows"]
        self.starts = {int(k): v for k, v in j["starts"].items()}
        self.ready = np.array([r["t"] + r["delay"] for r in self.rows])
        self.take = pd.read_csv("data/touches.csv").query("game == @self.game and event == 'take'").set_index("ply").video_time
        self.scene = {}
        for p in self.starts:
            a, b, move = position(self.game, p), position(self.game, p + 1), chess.Move.from_uci(GAMES[str(self.game)]["moves"][p - 1])
            draw = lambda x: Moment.draw_pieces(self, x)
            self.scene[p] = dict(board=a, move=move, san=a.san(move), pieces=draw(a), after=draw(b), camera=Camera(self.game, p % 2 == 0))
        self.wood, n = wood(), B // 2
        y, x = np.mgrid[0:n, 0:n] * 16 / B
        self.files, self.ranks, self.foot = x, 8 - y, None

    flip = False
    pixel = Moment.pixel

    def known(self, t, ply):
        return [r for r in self.rows[:np.searchsorted(self.ready, t, "right")] if r["ply"] == ply]

    def verdict(self, p):
        """Since when the move played had been the first choice, one second before the hand."""
        s, since = self.scene[p], None
        for r in self.known(self.take[p] - 1, p):
            if "chance" in r:
                first = max(r["chance"], key=r["chance"].get) == s["move"].uci()
                since = (since or r["t"] + r["delay"]) if first else None
        if since is None:
            return f"{s['san']} was not the first choice"
        w = self.take[p] - since
        return f"{(p + 1) // 2}{'.' if p % 2 else '...'}{s['san']} played, predicted {int(w // 60)} min {int(w % 60):02d} s before the hand moved"

    def picture(self, t, frame):
        """The image taken at time t, shown LATE seconds later with the gazes ready by then."""
        p = max(k for k, v in self.starts.items() if v <= t)
        s, hand = self.scene[p], t > self.take[p] - 0.5
        known = self.known(min(t, self.take[p] - 0.5) + LATE, p)
        seen = [r for r in known if "gaze" in r and t - r["t"] < 8]
        shown = [r for r in known if abs(r["t"] - t) < 0.6]
        fresh = bool(shown) and shown[-1]["seen"] and not hand and len(seen) > 1
        level = np.zeros((B // 2, B // 2))
        if seen:
            g, w = np.clip([r["gaze"] for r in seen], 0.15, 7.85), np.exp((np.array([r["t"] for r in seen]) - t) / 2)
            bell = lambda axis, c: np.exp(-((axis[:, None] - c) ** 2) / 2 / 0.85 ** 2)
            level = (bell(self.ranks[:, 0], g[:, 1]) * w) @ bell(self.files[0], g[:, 0]).T / max(w.sum(), 6) * 1.25
            level = 0.62 * np.clip(level, 0, 1)
        gaze = None
        if fresh:
            times = np.array([r["t"] for r in seen])

            def at(u, key, spread=0.13):
                w = np.exp(-0.5 * ((times - u) / spread) ** 2) + 1e-9 * (np.abs(times - u) == np.abs(times - u).min())
                return w @ np.array([r[key] for r in seen]) / w.sum()
            gaze, eyes = np.clip(at(t, "gaze"), 0.15, 7.85), at(t, "eyes")
            level = np.maximum(level, np.exp(-((self.files - gaze[0]) ** 2 + (self.ranks - gaze[1]) ** 2) / 2 / 0.75 ** 2))
        img = paint(self.wood, cv2.resize(level.astype(np.float32), (B, B), interpolation=cv2.INTER_CUBIC), 0.88)
        img = img * (1 - s["pieces"][1]) + s["pieces"][0] * s["pieces"][1]
        board = Image.fromarray(img.clip(0, 255).astype(np.uint8))
        d, q = ImageDraw.Draw(board), B / 8
        for k in range(8):
            d.text(((k + 1) * q - 6, B - 5), "abcdefgh"[k], font=FONTS[17, True, False], fill=(236, 210, 169) if k % 2 == 0 else (176, 127, 85), anchor="rs")
            d.text((6, k * q + 5), str(8 - k), font=FONTS[17, True, False], fill=(176, 127, 85) if k % 2 == 0 else (236, 210, 169), anchor="lt")
        if p - 1 in self.scene and t - self.starts[p] < 5:
            for c in (self.scene[p - 1]["move"].from_square, self.scene[p - 1]["move"].to_square):
                x, y = chess.square_file(c) * q, (7 - chess.square_rank(c)) * q
                d.rounded_rectangle([x + 4, y + 4, x + q - 4, y + q - 4], 11, outline=BLUE, width=6)
        if fresh:
            path = [np.clip(at(u, "gaze"), 0.15, 7.85) * [q, -q] + [0, B] for u in np.arange(min(max(t - 2, times[0]), t), t + 0.01, 0.05)]

            def trail(c):
                c.set_line_cap(1)
                for colour, thin, thick in (((1, 1, 1), 4, 11), (np.array(BLUE) / 255, 2, 6)):
                    for k in range(len(path) - 1):
                        u = (k + 1) / len(path)
                        c.move_to(*path[k])
                        c.line_to(*path[k + 1])
                        c.set_source_rgba(*colour, u)
                        c.set_line_width(thin + (thick - thin) * u)
                        c.stroke()
                for colour, radius, width in (((1, 1, 1), 22, 9), (np.array(BLUE) / 255, 22, 5)):
                    c.arc(*path[-1], radius, 0, 7)
                    c.set_source_rgb(*colour)
                    c.set_line_width(width)
                    c.stroke()
            ink, alpha = layer((B, B), trail)
            board = Image.fromarray((np.array(board) * (1 - alpha) + ink).clip(0, 255).astype(np.uint8))
        photo = s["camera"].draw(frame, gaze, eyes if fresh else None, p % 2 == 0)
        if shown and not shown[-1]["seen"] and not hand:
            badge(photo, "eyes hidden")
        rated, rows = [r for r in known if "chance" in r], []
        if rated:
            now, base = rated[-1]["chance"], rated[-1]["engines"]
            first, span = max(now, key=now.get), max(t - self.starts[p], 10)
            thin = rated[::max(1, len(rated) // 100)] + rated[-1:]
            for u in sorted(base, key=base.get, reverse=True)[:5]:
                rows.append((f"{base[u] * 100:.0f}%", [s["board"].san(chess.Move.from_uci(u))], [((r["t"] - self.starts[p]) / span, r["chance"][u]) for r in thin], now[u], u == first))
        if p - 1 in self.scene:
            self.foot = self.verdict(p - 1)
        clock = int(max(0, min(t, self.take[p]) - self.starts[p]))
        return compose(photo, board, f"{player(self.game, p)} to move", f"thinking {clock // 60}:{clock % 60:02d}", ("Stockfish + Maia-3", "with his gaze"), rows, self.foot or "Live prediction")


def live(name, first=0.0, last=None, out=None, fps=30):
    first, last = float(first), last and float(last)
    v = Live(name)
    a, b = v.begin + first, v.begin + last if last else v.end
    part = int(a // SEGMENT)
    raw = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{a - part * SEGMENT:.2f}", "-i", f"videos/g{v.game:02d}_{part:02d}.mp4", "-t", f"{b - a:.2f}",
                            "-vf", "crop=1440:900:0:0", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    ff, i, frame = writer(out or f"media/live_{name}.mp4", fps), 0, None
    while True:
        if i % (fps // 10) == 0:
            data = raw.stdout.read(1440 * 900 * 3)
            if len(data) < 1440 * 900 * 3:
                break
            frame = np.frombuffer(data, np.uint8).reshape(900, 1440, 3)
        ff.stdin.write(v.picture(a + i / fps, frame).tobytes())
        i += 1
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    if sys.argv[1] == "live":
        live(*sys.argv[2:6])
    else:
        moment(sys.argv[1])
