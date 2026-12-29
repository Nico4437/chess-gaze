"""Follow a game live: the video arrives at normal speed and the model has to keep up, without ever seeing the future.

python src/live.py 13 122 123        game 13, plies 122 and 123, replayed from videos/ in real time
Everything (face model, calibration, weights) was learned without game 13. The moves already played are given.
A graphics card is needed to keep up with the video.
"""
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import chess.engine
import numpy as np
import pandas as pd

from board import centre, corners, player, position, same_side
from eyes_visible import visible
from features import describe
from predict import closeness
from touches import FPS, SEGMENT, face
from train import HEAD, head_kernel

W, H, MEMORY = 1440, 900, 8.0                              # the prediction uses the last 8 seconds of gaze
VIEW = 700                                                 # the eyes are searched in this square, on the player's side


class Stream(threading.Thread):
    """Read the video at normal speed and keep only the latest frame."""
    def __init__(self, video, start, seconds):
        super().__init__(daemon=True)
        self.pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-re", "-ss", str(start), "-i", video, "-t", str(seconds), "-vf",
                                      f"crop={W}:{H}:0:0", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        self.last, self.over = None, False

    def run(self):
        while len(b := self.pipe.stdout.read(W * H * 3)) == W * H * 3:
            self.last = (self.last[0] + 1 if self.last else 0, time.time(), np.frombuffer(b, np.uint8).reshape(H, W, 3))
        self.over = True


class Position(threading.Thread):
    """Stockfish and Maia-3 on the current position."""
    def __init__(self, game, ply):
        super().__init__(daemon=True)
        self.board, self.game, self.ply, self.x = position(game, ply), game, ply, None

    def run(self):
        e = json.load(open("data/engines.json"))[f"{self.game}_{self.ply}"]["maia"]
        engine = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish") or "/usr/games/stockfish")
        lines = [(i["pv"][0].uci(), i["score"].pov(self.board.turn).score(mate_score=3000)) for i in engine.analyse(self.board, chess.engine.Limit(time=1.2), multipv=6)]
        engine.quit()
        self.legal, cp = list(e), {m: np.clip(v, -1000, 1000) for m, v in lines}
        loss = {m: (max(cp.values()) - v) / 100 for m, v in cp.items()}
        self.squares = np.array([np.r_[centre(m[:2]), centre(m[2:4])] for m in self.legal])
        self.x = np.array([[-min(loss.get(m, max(loss.values()) + 0.3), 3), -float(m not in loss), np.log(e[m] + 1e-5)] for m in self.legal])


class Eyes:
    """Head and eyes of the player to move, close to where they were in the last image."""
    def __init__(self):
        from ultralytics import YOLO
        self.net, self.last = YOLO("yolov8n-pose.pt"), None

    def find(self, frame, right):
        x0, y0 = (W - VIEW if right else 0), 60
        r = self.net(frame[y0:y0 + VIEW, x0:x0 + VIEW], verbose=False, conf=0.25, imgsz=320)[0]
        found = []
        for k, b in zip(r.keypoints.xy.cpu().numpy(), r.boxes.xyxy.cpu().numpy()) if len(r.boxes) else []:
            seen = k[:, 0] > 0
            if seen[:5].sum() > 1:
                k = k + [x0, y0]
                head = k[:5][seen[:5]].mean(0)
                found.append((np.hypot(*(head - self.last)) if self.last is not None else b[0] - b[2], head, k[1:3][seen[1:3]].mean(0) if seen[1:3].any() else k[0]))
        if not found:
            self.last = None
            return None
        _, head, eyes = min(found, key=lambda f: f[0])
        self.last = head
        return head, eyes


class Smooth:
    """One euro filter: steady when the eyes rest, quick when they jump. Uses the past only."""
    def __init__(self, slow=0.35, quick=0.35):
        self.slow, self.quick, self.t, self.p, self.v = slow, quick, None, None, 0

    def __call__(self, t, p):
        if self.t is None or t - self.t > 1.5:
            self.p, self.v = np.array(p, float), np.zeros(2)
        else:
            dt = t - self.t
            part = lambda cut: 1 / (1 + 1 / (2 * np.pi * cut * dt))
            self.v = self.v + part(0.6) * ((p - self.p) / max(dt, 0.1) - self.v)
            self.p = self.p + part(self.slow + self.quick * np.hypot(*self.v)) * (p - self.p)
        self.t = t
        return self.p


def main(game, first, last):
    d = pd.read_csv("data/touches.csv").query("game == @game and event == 'place'").set_index("ply").video_time
    starts = {p: float(d[p - 1]) for p in range(first, last + 1)}
    begin, end = starts[first] + 0.5, float(d[last]) + 1
    part = int(begin // SEGMENT)
    eyes, cal = Eyes(), json.load(open(f"models/without_{game}.json"))
    net, detector = np.load(f"models/gaze_without_{game}.npz"), dict(np.load("models/eyes_visible.npz"))
    net = {k: net[k] for k in net.files}
    middle, softmax = corners(game).mean(0), lambda u: np.exp(u - np.logaddexp.reduce(u))
    for _ in range(3):                                     # warm up before the stream starts
        describe([np.zeros((200, 200, 3), np.uint8)])
        eyes.find(np.zeros((H, W, 3), np.uint8), True)
    stream, out, points, now, done, smooth = Stream(f"videos/g{game:02d}_{part:02d}.mp4", begin - part * SEGMENT, end - begin), [], [], None, -1, Smooth()
    stream.start()
    while not stream.over:
        if stream.last is None or stream.last[0] == done:
            time.sleep(0.002)
            continue
        done, arrival, frame = stream.last
        t = begin + done / FPS
        ply = max(p for p in starts if starts[p] <= t)
        if now is None or now.ply != ply:
            now, points, smooth, eyes.last = Position(game, ply), [], Smooth(), None
            now.start()
        black, row = ply % 2 == 0, dict(t=round(t, 1), ply=ply, seen=False)
        found = eyes.find(frame, black)
        crop = face(frame, found[0]) if found else None
        if crop is not None and crop.shape == (200, 200, 3):
            f = describe([crop[:, ::-1] if black else crop])[0]
            h = (found[0] - middle) / 100
            h = (np.array([[-h[0] if black else h[0], h[1]]]) - net["head_mean"]) / net["head_std"]
            p = net["centre"] + ((f.reshape(1, -1) - net["mean"]) / net["std"]) @ net["face"] + HEAD * head_kernel(h, net["heads"]) @ net["head"]
            p = ((p - cal["zero"]) @ np.array(cal["back"]) - cal["shift"][f"{player(game, ply)} {ply % 2}"])[0]
            p[1] = same_side(p[1], black)
            row.update(seen=bool(visible(f[None], detector)[0]), raw=p.round(2).tolist(), eyes=found[1].round(1).tolist())
            if row["seen"]:
                points.append((t, p))
                row["gaze"] = smooth(t, p).round(2).tolist()
        recent = np.array([p for u, p in points if t - u <= MEMORY])
        if now.x is not None:
            w = cal["weights"]
            row["engines"] = dict(zip(now.legal, softmax(now.x @ w["sm"]).round(4).tolist()))
            row["chance"] = dict(zip(now.legal, softmax(np.c_[now.x, closeness(recent, now.squares).mean(0)] @ w["smg"]).round(4).tolist())) if len(recent) else row["engines"]
        row["delay"] = round(time.time() - arrival, 3)
        out.append(row)
    Path("data/live").mkdir(exist_ok=True)
    json.dump(dict(game=game, starts=starts, begin=begin, end=end, rows=out), open(f"data/live/{game}_{first}_{last}.json", "w"), separators=(",", ":"))
    delays = np.array([r["delay"] for r in out])
    print(f"{len(out)} gazes in {end - begin:.0f} s, {len(out) / (end - begin):.1f} per second, delay {np.median(delays):.2f} s (longest {delays.max():.2f} s)")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]))
