#!/usr/bin/env python3
"""Engine analysis of rated website games, for the admin panel's anti-cheat review.

The website's engine runs in the player's browser, so the server can only check
that games are legal and plausibly timed. This script does the expensive checks
offline with real engines and posts the findings back to each game:

  1. Engine integrity. Every "engine" move in the game is re-checked with NAGS. A
     genuine game's engine moves are almost always among NAGS's top choices. Many
     engine moves that NAGS would never play mean the in-browser engine was
     tampered with (weakened, or its moves replaced).
  2. Engine assistance. The player's own moves are compared with a strong
     engine's choices. Humans make mistakes; sustained top-engine-move matching
     with a very low average centipawn loss is the classic sign of a player
     copying moves from an engine.

Neither check proves cheating on its own. Both feed a suspicion score (which can
only raise a game's live score) and the details appear in web/admin.html, where
a person makes the call.

Usage:
  export NAGS_ADMIN_TOKEN=...            # the Worker's ADMIN_TOKEN secret
  python tools/anticheat.py --nags build/nags_enhanced [--strong /usr/bin/stockfish]
         [--api https://nags-leaderboard.nags-chess.workers.dev] [--status flagged|wins|unreviewed|all]
         [--limit 50] [--reanalyse] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

import chess
import chess.engine

LEVEL_MS = {"casual": 100, "club": 500, "expert": 2000, "master": 6000}
OPENING_PLIES = 16       # book-like opening moves are skipped for the assistance check
MATE_CP = 10000


def api(base: str, token: str, method: str, path: str, body=None):
    req = urllib.request.Request(
        base.rstrip("/") + "/api/admin" + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Admin {token}", "Content-Type": "application/json",
                 "User-Agent": "nags-anticheat"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def cp(score: chess.engine.PovScore, color: chess.Color) -> int:
    return score.pov(color).score(mate_score=MATE_CP)


def move_loss(engine: chess.engine.SimpleEngine, board: chess.Board, move: chess.Move,
              limit: chess.engine.Limit) -> tuple[int, bool, int]:
    """(centipawn loss of `move`, whether it was the engine's choice, best eval).

    Works with any UCI engine: no MultiPV or searchmoves needed. The played move is
    scored by searching the position after it."""
    me = board.turn
    info = engine.analyse(board, limit)
    best = cp(info["score"], me)
    if info.get("pv") and info["pv"][0] == move:
        return 0, True, best
    board.push(move)
    try:
        if board.is_checkmate():
            after = MATE_CP
        elif board.is_game_over():
            after = 0
        else:
            after = cp(engine.analyse(board, limit)["score"], me)
    finally:
        board.pop()
    return max(0, min(1000, best - after)), False, best


def engine_integrity(nags: chess.engine.SimpleEngine, moves: list[str], human: chess.Color, ms: int) -> dict:
    """How often the game's engine moves are ones NAGS itself would play."""
    board = chess.Board()
    checked = odd = 0
    worst = []
    limit = chess.engine.Limit(time=max(ms, 200) / 1000)
    for i, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        if board.turn != human and not board.is_game_over():
            loss, _, _ = move_loss(nags, board, move, limit)
            if loss > 150:
                odd += 1
                worst.append({"ply": i + 1, "move": uci, "loss_cp": loss})
            checked += 1
        board.push(move)
    rate = odd / checked if checked else 0.0
    return {"engine_moves_checked": checked, "engine_moves_implausible": odd,
            "engine_implausible_rate": round(rate, 3),
            "worst_engine_moves": sorted(worst, key=lambda w: -w["loss_cp"])[:5]}


def assistance(strong: chess.engine.SimpleEngine, moves: list[str], human: chess.Color, think: float) -> dict:
    """Top-move match rate and average centipawn loss of the player's own moves."""
    board = chess.Board()
    n = top1 = 0
    losses = []
    limit = chess.engine.Limit(time=think)
    for i, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        # Skip the opening, forced moves and positions already decided either way.
        if (board.turn == human and i >= OPENING_PLIES and not board.is_game_over()
                and board.legal_moves.count() > 1):
            loss, matched, best = move_loss(strong, board, move, limit)
            if abs(best) <= 1000:
                n += 1
                top1 += matched
                losses.append(loss)
        board.push(move)
    acpl = sum(losses) / n if n else None
    return {"player_moves_scored": n, "player_top1_rate": round(top1 / n, 3) if n else None,
            "player_acpl": round(acpl, 1) if acpl is not None else None}


def score(a: dict) -> tuple[int, list[str]]:
    reasons, s = [], 0
    if a["engine_moves_checked"] >= 5 and a["engine_implausible_rate"] >= 0.2:
        s += 70 if a["engine_implausible_rate"] >= 0.35 else 45
        reasons.append("engine played many moves NAGS would not (tampered engine?)")
    n, t1, acpl = a.get("player_moves_scored", 0), a.get("player_top1_rate"), a.get("player_acpl")
    if n >= 15 and t1 is not None:
        if t1 >= 0.85 and acpl <= 12:
            s += 70
            reasons.append("player matched the top engine move almost every time")
        elif t1 >= 0.7 and acpl <= 20:
            s += 40
            reasons.append("player accuracy at engine level")
    return min(100, s), reasons


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="https://nags-leaderboard.nags-chess.workers.dev")
    ap.add_argument("--nags", required=True, help="NAGS UCI binary (e.g. build/nags_enhanced)")
    ap.add_argument("--strong", help="strong UCI engine for the assistance check (default: --nags)")
    ap.add_argument("--think", type=float, default=0.5, help="seconds per position for the assistance check")
    ap.add_argument("--status", default="wins", choices=["flagged", "wins", "unreviewed", "all"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--reanalyse", action="store_true", help="also redo games already analysed")
    ap.add_argument("--dry-run", action="store_true", help="print results without posting them")
    args = ap.parse_args()

    token = os.environ.get("NAGS_ADMIN_TOKEN")
    if not token:
        sys.exit("Set NAGS_ADMIN_TOKEN to the Worker's admin token.")

    q = urllib.parse.urlencode({"status": args.status, "limit": min(args.limit, 200), "sort": "suspicion"})
    games = [g for g in api(args.api, token, "GET", "/games?" + q)["games"]
             if args.reanalyse or not g["analysed"]]
    if not games:
        print("Nothing to analyse.")
        return 0

    nags = chess.engine.SimpleEngine.popen_uci(args.nags)
    strong = chess.engine.SimpleEngine.popen_uci(args.strong) if args.strong else nags
    try:
        for summary in games:
            g = api(args.api, token, "GET", f"/games/{summary['id']}")
            moves = g["moves"].split() if g.get("moves") else []
            if not moves:
                print(f"{g['id']} {g['name']}: no moves recorded, skipped")
                continue
            human = chess.WHITE if g["color"] == "w" else chess.BLACK
            result = engine_integrity(nags, moves, human, LEVEL_MS[g["level"]])
            result.update(assistance(strong, moves, human, args.think))
            result["suspicion"], result["reasons"] = score(result)
            result["strong_engine"] = os.path.basename(args.strong or args.nags)
            print(f"{g['id']} {g['name']} {g['level']} {g['result']}: suspicion {result['suspicion']} "
                  f"(engine odd {result['engine_implausible_rate']:.0%}, top1 {result['player_top1_rate']}, "
                  f"acpl {result['player_acpl']}) {'; '.join(result['reasons'])}")
            if not args.dry_run:
                api(args.api, token, "POST", f"/games/{g['id']}/analysis", {"analysis": result})
    finally:
        nags.quit()
        if strong is not nags:
            strong.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
