"""The three steps on real images, always the same player from the same side. Needs the match in videos/."""
import json

import chess
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from board import board_to_image, corners
from features import describe
from player_video import PH as H, PW as W, Camera
from touches import face, frames, head
from train import HEAD, head_kernel
from video import BLUE, INK, SOFT, font

GAME, PLY, BEFORE = 13, 83, 5.0                            # Sindarov, and seconds before the hand for the third image


def gaze(img, xy):
    """Model and calibration learned without this game."""
    n, c = np.load(f"models/gaze_without_{GAME}.npz"), json.load(open(f"models/without_{GAME}.json"))
    h = ((xy - corners(GAME).mean(0)) / 100 - n["head_mean"]) / n["head_std"]
    p = n["centre"] + (describe([face(img, xy)]).reshape(1, -1) - n["mean"]) / n["std"] @ n["face"] + HEAD * head_kernel(h[None], n["heads"]) @ n["head"]
    return np.clip(((p - c["zero"]) @ np.array(c["back"]) - c["shift"]["Sindarov 1"])[0], 0.15, 7.85)


def main():
    from ultralytics import YOLO
    pose, cam = YOLO("yolov8n-pose.pt"), Camera(GAME, False)
    t = pd.read_csv("data/touches.csv").query("game == @GAME and ply == @PLY and event == 'take'").iloc[0]
    img = frames(GAME, round(t.video_time + 0.1, 1), 0.1, (0, 0, 1440, 900))[0].copy()
    s = chess.parse_square(t.square)
    q = cv2.perspectiveTransform(np.float32([[[chess.square_rank(s) + b, chess.square_file(s) + a] for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]]), board_to_image(GAME))[0]
    hx, hy = head(pose, img, False, 700)
    first, second = img.copy(), (img * 0.22 + 255 * 0.78).astype(np.uint8)
    cv2.polylines(first, [np.int32(q * 16)], True, BLUE[::-1], 5, cv2.LINE_AA, 4)
    x, y, r = int(hx), int(hy), 100
    second[y - r:y + r, x - r:x + r] = img[y - r:y + r, x - r:x + r]
    cv2.rectangle(second, (x - r, y - r), (x + r, y + r), BLUE[::-1], 5, cv2.LINE_AA)
    later = frames(GAME, round(t.video_time - BEFORE, 1), 0.1, (0, 0, 1440, 900))[0]
    k = pose(later, verbose=False, conf=0.3)[0]
    k = min(k.keypoints.xy.cpu().numpy(), key=lambda p: np.hypot(*(p[:5][p[:5, 0] > 0].mean(0) - [hx, hy])) if (p[:5, 0] > 0).any() else 1e9)
    look = gaze(later, head(pose, later, False, 700))
    print("looks at", look.round(1))
    views = cam.draw(first, None, None, False), cam.draw(second, None, None, False), cam.draw(later, look, k[1:3][k[1:3, 0] > 0].mean(0), False)
    out = Image.new("RGB", (3 * W + 2 * 70 + 40, H + 150), "white")
    d = ImageDraw.Draw(out)
    texts = (("1. Calibrate", "A hand touches a piece:", "the true square is known"), ("2. Learn", "The model sees only the face", "and learns to give the square"),
             ("3. Follow", "No hand needed any more:", "line of sight and heatmap, on every image"))
    for i, (im, (a, b, c)) in enumerate(zip(views, texts)):
        x = 20 + i * (W + 70)
        d.text((x, 40), a, font=font(32, True), fill=INK, anchor="ls")
        out.paste(im, (x, 60))
        d.text((x, H + 94), b, font=font(24), fill=SOFT, anchor="ls")
        d.text((x, H + 126), c, font=font(24), fill=SOFT, anchor="ls")
        if i < 2:
            u, v = x + W + 14, 60 + H // 2
            d.line([u, v, u + 28, v], fill=(138, 138, 138), width=4)
            d.polygon([(u + 26, v - 9), (u + 42, v), (u + 26, v + 9)], fill=(138, 138, 138))
    out.save("media/how_it_works_photo.png")


if __name__ == "__main__":
    main()
