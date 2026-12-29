"""Ask Stockfish and Maia-3 about every move, writes data/engines.json.

python src/engines.py maia3-79m.pt 12       game 12 only, no number for all the games
Needs Stockfish, and Maia-3 from github.com/CSSLab/maia3 with its 79M weights. The published file was made with
Stockfish 16, 1.2 s and 6 lines per position. Its search is limited by time, so a new run gives slightly different values.
"""
import json
import shutil
import sys

import chess
import chess.engine
import pandas as pd
import torch

from board import GAMES, player, position

ELO = {"Sindarov": 2782, "Gukesh": 2710}


def thinking_time(game, ply, when):
    """Seconds between the piece placed by the opponent and the piece taken by the player."""
    if (ply - 1, "place") in when:
        return round(when[ply, "take"] - when[ply - 1, "place"], 1)
    times = GAMES[str(game)]["times"]                      # otherwise, from the board shown on the broadcast
    before = times[ply - 2] if ply > 1 else 0.0
    return None if before is None or times[ply - 1] is None else round(times[ply - 1] - before, 1)


class Maia:
    def __init__(self, weights):
        from maia3 import uci
        self.uci = uci
        a = uci.parse_args(["--model", "maia3-79m", "--checkpoint-path", weights, "--device", "cpu", "--no-use-amp", "--use-uci-history"])
        try:
            self.engine = uci.Maia3UCIEngine(a)
        except Exception:
            self.engine = uci.Maia3UCIEngine(uci.resolve_config(a))
        self.engine.ensure_model_loaded()

    def __call__(self, game, ply):
        """Probability of each legal move for a player of this strength."""
        e, moves = self.engine, GAMES[str(game)]["moves"][:ply - 1]
        e.cmd_position("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        own, other = (torch.tensor([ELO[player(game, p)]]) for p in (ply, ply + 1))
        with torch.no_grad():
            u = e.model(e._tokens_from_history(e.history).unsqueeze(0), own, other)[0][0].float()
        p = torch.softmax(u.masked_fill(~self.uci.get_legal_moves_mask(e.board, e.all_moves_dict), float("-inf")), -1)
        return {e._move_from_index(i).uci(): round(float(p[i]), 4) for i in torch.where(p > 0)[0]}


def main(weights, games):
    touches = pd.read_csv("data/touches.csv")
    maia, stockfish, out = Maia(weights), chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish") or "/usr/games/stockfish"), {}
    stockfish.configure({"Threads": 1, "Hash": 256})
    for game in games or map(int, GAMES):
        d = touches[touches.game == game]
        when = dict(zip(zip(d.ply, d.event), d.video_time))
        for ply in sorted({p for p, _ in when}):
            if (ply, "take") in when and (ply, "place") in when:
                lines = stockfish.analyse(position(game, ply), chess.engine.Limit(time=1.2), multipv=6)
                out[f"{game}_{ply}"] = dict(think=thinking_time(game, ply, when), stockfish=[[x["pv"][0].uci(), x["score"].white().score(mate_score=3000)] for x in lines], maia=maia(game, ply))
        print("game", game, len(out), "moves")
    stockfish.quit()
    json.dump(out, open("data/engines.json" if not games else "work/engines.json", "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1], list(map(int, sys.argv[2:])))
