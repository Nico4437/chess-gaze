# Chess gaze

**What is going on in a grandmaster's head? His eyes help find his next move, live.** At the 2026 World Chess Championship, Sindarov took the title from Gukesh. From the normal video of their games, this project estimates where each player looks on the board, and uses it to help predict the move he is about to play.

[![Sindarov's gaze before 16...h5](media/player_12_32.gif)](media/player_12_32.mp4)

*Sindarov, last 20 seconds before 16...h5. His eyes come back to this side of the board several times in the last 10 seconds. The line goes from his eyes to the square he looks at. On the left, how much he looks at each of Stockfish's five best moves.*

Imagine it on a broadcast: while the player thinks, everyone sees what he is looking at, and which move is coming. Tested on 12 of the 13 games of the match (all but the first): 50 hours of video, no eye tracker, no special camera.

## How it works: automatic calibration

An eye tracker asks you to look at dots on a screen. Here, **the pieces are the dots**: a player looks at the piece he grabs, so every move is a free calibration point. No gaze was labelled by hand.

![Calibrate, learn, follow](media/how_it_works_photo.png)

| 1,518 calibration points, found automatically | More touches, better gaze |
|---|---|
| ![Squares touched by the players](media/calibration_points.png) | ![Average error against the number of touches](media/calibration_curve.png) |

This assumes that a player looks at the piece as he touches it. The model, DINOv2, looks at the face and at a close-up of the eyes. Its average error is 1.4 squares, against 2.3 without the image, so read the heatmap as an area. After calibration, the gaze follows the hand all over the board, on games the model never saw. Blue: where the piece is touched. Heatmap: where the model says the player looks.

![Calibrated gaze for touches in eight parts of the board](media/zones.png)

## It works live

Add the gaze to a chess engine, and it becomes a live prediction. Each legal move gets a score from three things:

- **Stockfish**: how much worse it is than the best move.
- **The gaze**: how close his eyes stay to the squares where the move starts and ends.
- **Maia-3**, in support: how often human players choose it. It learned from online blitz games, not from grandmasters.

The three are multiplied, then scaled so that all the legal moves add up to 100%. How much each one counts is learned on the other games, to make the moves really played as likely as possible. Below, "the engines" means the same calculation without the gaze.

Game 13, three moves in a row. The video plays at normal speed, the model never sees the future, and it was trained without this game.

[![Live prediction of 61...Bf6](media/live_game13.gif)](media/live_game13.mp4)

*Gukesh starts to think, and the prediction changes. Click for the full 6 minutes, in real time.*

- **61...Bf6, Gukesh.** Stockfish sees 61...Bf6 and 61...Qb2+ as almost equal, and human habits point to 61...Qb2+, so the engines expect that one. After 11 seconds, the gaze switches the prediction to 61...Bf6, and it stays there until he plays it, more than 3 and a half minutes later.
- **62.Qxa5, Sindarov, and 62...Be5, Gukesh.** Already the first choice of the engines. The gaze agrees, after 5 seconds of doubt on the second one.

Where the score comes from, 200 seconds into Gukesh's thinking:

| 61...Bf6 compared with 61...Qb2+ | |
|---|---|
| Stockfish: 0.04 pawn better | × 1.10 |
| Maia-3: it expects a human to play it 22% of the time, against 51% | × 0.64 |
| Gaze: closer to the squares of 61...Bf6 | × 2.48 |
| **Combined score: 45.5% against 26.2%** | **× 1.74** |

It reads all 10 images per second of the video on a laptop graphics card (RTX 4080), less than 0.1 second after each image.

This is a good example, picked by hand. The next section counts every move.

## The gaze adds a small but real signal

How often is the move really played found at the first try?

![Moves found by Stockfish, by the engines, and by the engines with the gaze](media/prediction.png)

Over 570 moves, **the gaze makes the move played 2% more likely** than with the engines alone (95% interval: 0.3% to 4%). With the gaze taken from another move, this gain disappears.

It finds 21 moves the engines had missed, and loses 13. That is 1.4 points more, too few to be sure (95% interval: -0.7 to 3.3).

With Stockfish only, without Maia-3, the gaze makes the move played 4% more likely (1.7% to 6.4%), but does not find more moves (49.8% to 50.0%).

| Gain by thinking time | Gaze and move played |
|---|---|
| ![Gain by thinking time](media/thinking_time.png) | ![Rank of the move played, by time before the hand](media/before_hand.png) |

- **It helps most on moves thought for 15 seconds to 5 minutes**, where the move played becomes 3 to 4% more likely. Elsewhere, no clear gain is measured.
- **The signal is there 8 seconds before the hand moves**, and is strongest in the last second.

*Left: gain over the engines, grey lines are 95% intervals. Right: lower means the gaze is closer to the move played.*

Each game is read by a model that never saw it. The method itself was chosen on these same 12 games, so a new match could give a slightly lower result.

## See it on real moves

Each board shows **all the gaze of the last 20 seconds** or so before the move. Blue: the move he then plays. Click a board for the video.

| Gukesh, 21.g4 | Sindarov, 16...h5 | Gukesh, 29.Rhh1 | Sindarov, 17...g6 |
|---|---|---|---|
| [![21.g4](media/12_41.png)](media/12_41.mp4) | [![16...h5](media/12_32.png)](media/12_32.mp4) | [![29.Rhh1](media/12_57.png)](media/12_57.mp4) | [![17...g6](media/12_34.png)](media/12_34.mp4) |
| **Sindarov, 26...Be5** | **Sindarov, 27...Bf4+** | **Gukesh, 17...Bf5** | **Gukesh, 35...Bd5+** |
| [![26...Be5](media/12_52.png)](media/12_52.mp4) | [![27...Bf4+](media/12_54.png)](media/12_54.mp4) | [![17...Bf5](media/3_34.png)](media/3_34.mp4) | [![35...Bd5+](media/3_70.png)](media/3_70.mp4) |

These are good examples, picked by hand. The charts above count every move.

## Run it

```bash
pip install -r requirements.txt     # ffmpeg is also needed for the videos
python src/train.py                 # face to square, tested game by game
python src/before_hand.py           # gaze in the seconds before each move
python src/calibrate.py             # calibration
python src/predict.py               # engines with and without the gaze
python src/figures.py               # charts and boards
python src/video.py                 # clips
```

The match video is not included. With your own copy, cut in 20-minute parts at 10 images per second (`videos/g12_00.mp4`, `g12_01.mp4`...), these also work:

```bash
python src/read_broadcast.py 12     # date the moves
python src/touches.py 12            # find when a hand touches a piece
python src/features.py              # describe the faces
python src/track.py 12 54           # follow the gaze before one move, needs Stockfish
python src/live.py 13 122 124       # live prediction at normal speed
python src/player_video.py 12_32    # clip with the player
```

A graphics card is needed for `live.py`, and makes `features.py` much faster.

Built with DINOv2, YOLOv8 pose, PyTorch, scikit-learn, Stockfish 16, Maia-3 and python-chess.

## License

The code is under the [AGPL-3.0 license](LICENSE). The images and videos of the match belong to FIDE and are not covered by it.
