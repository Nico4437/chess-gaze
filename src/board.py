"""Board geometry shared by all the scripts."""
import json

import chess
import cv2
import numpy as np

SETUP = json.load(open("data/broadcast.json"))
GAMES = json.load(open("data/games.json"))


def centre(square):
    """Centre of a square as (file, rank), from 0 to 8."""
    s = chess.parse_square(square) if isinstance(square, str) else square
    return np.array([chess.square_file(s) + 0.5, chess.square_rank(s) + 0.5])


def position(game, ply):
    """Board just before a ply, counted from 1."""
    b = chess.Board()
    for m in GAMES[str(game)]["moves"][:ply - 1]:
        b.push(chess.Move.from_uci(m))
    return b


def corners(game):
    return np.float32(SETUP["board_corners"][str(game)])


def board_to_image(game):
    """Homography from (rank, file) to the video image."""
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]), corners(game))


def player(game, ply):
    return GAMES[str(game)]["white" if ply % 2 else "black"]


def same_side(rank, black):
    """Show both players as if they sat on the same side."""
    return np.where(black, 8 - np.asarray(rank, float), rank)
