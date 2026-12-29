"""Learn to tell when the eyes cannot be read: hidden by a hand, or away from the board.

python src/eyes_visible.py        needs the video of game 12, writes models/eyes_visible.npz
data/eyes_labels.csv: images of game 12 sorted by eye. These are the only labels made by hand in the project.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from ultralytics import YOLO

from board import corners
from features import describe
from touches import face, frames, head

GAME = 12


def summary(faces):
    """Output of describe(), averaged on 3 x 2 zones of the face."""
    return faces.reshape(len(faces), 2048, 3, 2, 3, 2).mean((3, 5)).reshape(len(faces), -1)


def visible(faces, model):
    return summary(faces) @ model["w"] + model["b"] > 0


def main():
    pose, x, y, when = YOLO("yolov8n-pose.pt"), [], [], []
    for t in pd.read_csv("data/eyes_labels.csv").itertuples():
        f, black = frames(GAME, t.video_time, 0.1, (0, 0, 1440, 900))[0], t.side == "black"
        xy = head(pose, f, black, corners(GAME).mean(0)[0])
        if xy is None:
            continue
        crop = face(f, xy)
        x.append(describe([crop[:, ::-1] if black else crop])[0])
        y.append(t.hidden == 0)
        when.append(t.video_time)
    x, y = summary(np.array(x)), np.array(y)
    mean, std = x.mean(0), x.std(0) + 1e-6
    model = LogisticRegression(C=0.003, max_iter=500, class_weight="balanced")
    guess = cross_val_predict(model, (x - mean) / std, y, cv=GroupKFold(8), groups=np.array(when) // 150)
    print(f"{len(y)} images, visible found {guess[y].mean():.0%}, hidden found {(~guess[~y]).mean():.0%}, on parts of the game never seen")
    model.fit((x - mean) / std, y)
    w = model.coef_[0] / std
    np.savez_compressed("models/eyes_visible.npz", w=w.astype(np.float32), b=np.float32(model.intercept_[0] - w @ mean))


if __name__ == "__main__":
    main()
