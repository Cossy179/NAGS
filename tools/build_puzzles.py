#!/usr/bin/env python3
"""Build web/data/puzzles.json for the NAGS puzzle page.

Source: the Lichess puzzle database (CC0), https://database.lichess.org/#puzzles
Columns: PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags
The FEN is the position BEFORE the opponent's move; Moves[0] is that opponent
move and the solver plays Moves[1], Moves[3], ...

Only the start of the (large) export is needed, e.g.

    curl -sS https://database.lichess.org/lichess_db_puzzle.csv.zst \
      | zstd -dc | head -n 200000 > /some/empty/dir/puzzles.csv
    python3 -I tools/build_puzzles.py /some/empty/dir/puzzles.csv

The selection is deterministic for a given input: rows are filtered for quality,
bucketed by rating band, and picked in input order while balancing themes,
side to move and promotions. Every move sequence is validated with python-chess.

`--sample` builds a small placeholder set from hand-made positions in this file
(for development when the Lichess export is not reachable). It is labelled as
such in the output and must be replaced by a real build before release.
"""
import argparse
import csv
import datetime
import io
import json
import sys

import chess

BANDS = [  # (difficulty, lo, hi, quota)
    ('easy', 600, 1200, 28),
    ('medium', 1200, 1600, 28),
    ('hard', 1600, 2000, 24),
    ('expert', 2000, 2401, 20),
]
MIN_POPULARITY = 85
MIN_PLAYS = 1000
MAX_RD = 90
MAX_SOLVER_MOVES = 4
MIN_PROMOTIONS = 6
# Themes worth showing in the filter; others (lengths, phases, 'advantage'...) are dropped.
SHOW_THEMES = {
    'mate', 'mateIn1', 'mateIn2', 'mateIn3', 'fork', 'pin', 'skewer', 'discoveredAttack',
    'doubleCheck', 'sacrifice', 'deflection', 'attraction', 'backRankMate', 'smotheredMate',
    'hangingPiece', 'trappedPiece', 'promotion', 'underPromotion', 'advancedPawn',
    'endgame', 'middlegame', 'opening', 'kingsideAttack', 'quietMove', 'defensiveMove',
    'xRayAttack', 'zugzwang', 'intermezzo', 'clearance', 'interference', 'capturingDefender',
    'exposedKing', 'enPassant', 'castling',
}

# Placeholder positions (not from Lichess). Lichess format: fen before opponent move.
SAMPLE = [
    ('s-backrank-w', '6k1/p4ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1', 'a7a6 d1d8', 700, 'mate mateIn1 backRankMate endgame'),
    ('s-backrank-b', '3r2k1/5ppp/8/8/8/8/P4PPP/6K1 w - - 0 1', 'a2a3 d8d1', 720, 'mate mateIn1 backRankMate endgame'),
    ('s-scholar', 'r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3', 'g8f6 h5f7', 650, 'mate mateIn1 opening'),
    ('s-fool', 'rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2', 'g2g4 d8h4', 600, 'mate mateIn1 opening'),
    ('s-promo-w', 'k7/2P4p/1K6/8/8/8/8/8 b - - 0 1', 'h7h6 c7c8q', 900, 'mate mateIn1 promotion endgame'),
    ('s-promo-b', '8/8/8/8/8/1k6/2p4P/K7 w - - 0 1', 'h2h3 c2c1q', 920, 'mate mateIn1 promotion endgame'),
    ('s-fork', 'r3k3/7p/8/3N4/8/8/8/4K3 b - - 0 1', 'h7h6 d5c7 e8d7 c7a8', 1100, 'fork endgame'),
    ('s-smother', 'r5k1/6pp/8/6N1/8/8/1Q6/6K1 b - - 0 1', 'a8e8 b2b3 g8h8 g5f7 h8g8 f7h6 g8h8 b3g8 e8g8 h6f7', 1900, 'mate smotheredMate sacrifice middlegame'),
    ('s-skewer', '7R/8/3k4/8/8/7K/8/3q4 b - - 0 1', 'd1d2 h8d8 d6e5 d8d2', 1300, 'skewer endgame'),
]


def solver_moves(moves):
    return moves[1::2]


def validate(fen, moves):
    """Returns the board after all moves, or raises ValueError."""
    board = chess.Board(fen)
    for i, uci in enumerate(moves):
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise ValueError(f'illegal move {i}: {uci}')
        board.push(mv)
    if len(moves) < 2 or len(moves) % 2:
        raise ValueError('expected opponent move + solver/opponent pairs ending with solver')
    return board


def difficulty(rating):
    for name, lo, hi, _ in BANDS:
        if lo <= rating < hi:
            return name
    return 'easy' if rating < BANDS[0][1] else 'expert'


def has_promo(moves):
    return any(len(m) == 5 for m in solver_moves(moves))


def entry(pid, fen, moves, rating, themes):
    return {
        'id': pid, 'fen': fen, 'moves': moves, 'rating': rating,
        'difficulty': difficulty(rating),
        'themes': sorted(t for t in themes if t in SHOW_THEMES),
        'url': f'https://lichess.org/training/{pid}' if not pid.startswith('s-') else '',
    }


def read_rows(path):
    if path.endswith('.zst'):
        import zstandard
        fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, 'rb')), encoding='utf-8')
    else:
        fh = open(path, encoding='utf-8', newline='')
    with fh:
        yield from csv.DictReader(fh)


def select(rows):
    cands = {name: [] for name, *_ in BANDS}
    for r in rows:
        try:
            rating, rd = int(r['Rating']), int(r['RatingDeviation'])
            pop, plays = int(r['Popularity']), int(r['NbPlays'])
        except (KeyError, ValueError):
            continue
        if pop < MIN_POPULARITY or plays < MIN_PLAYS or rd > MAX_RD or not (BANDS[0][1] <= rating < BANDS[-1][2]):
            continue
        moves = r['Moves'].split()
        if not (2 <= len(moves) <= 2 * MAX_SOLVER_MOVES) or len(moves) % 2:
            continue
        pid = r['PuzzleId']
        if not pid.isalnum():
            continue
        try:
            validate(r['FEN'], moves)
        except ValueError:
            continue
        themes = r['Themes'].split()
        cands[difficulty(rating)].append(entry(pid, r['FEN'], moves, rating, themes))

    chosen = []
    promos_needed = MIN_PROMOTIONS
    for name, lo, hi, quota in BANDS:
        pool = cands[name]
        picked, theme_count, sides = [], {}, {'w': 0, 'b': 0}
        # Reserve promotions first (spread over bands).
        want_promo = min(2, promos_needed)
        for p in pool:
            if want_promo and has_promo(p['moves']):
                picked.append(p); want_promo -= 1; promos_needed -= 1
        # Then greedily pick, scoring under-represented themes and sides.
        rest = [p for p in pool if p not in picked]
        while len(picked) < quota and rest:
            def score(p):
                solver = 'b' if chess.Board(p['fen']).turn == chess.WHITE else 'w'
                th = min((theme_count.get(t, 0) for t in p['themes']), default=9)
                return (th, sides[solver])
            best = min(rest, key=score)  # min keeps input order among ties: deterministic
            rest.remove(best)
            picked.append(best)
            for t in best['themes']:
                theme_count[t] = theme_count.get(t, 0) + 1
            sides['b' if chess.Board(best['fen']).turn == chess.WHITE else 'w'] += 1
        chosen += picked
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', help='lichess_db_puzzle.csv (or .csv.zst), may be truncated')
    ap.add_argument('--sample', action='store_true', help='build placeholder data from built-in positions')
    ap.add_argument('-o', '--out', default='web/data/puzzles.json')
    ap.add_argument('--date', help='generated date (YYYY-MM-DD); default today UTC')
    a = ap.parse_args()
    if a.sample:
        puzzles = []
        for pid, fen, mv, rating, themes in SAMPLE:
            validate(fen, mv.split())
            puzzles.append(entry(pid, fen, mv.split(), rating, themes.split()))
        source = 'NAGS placeholder sample (hand-made positions, not from Lichess); rebuild from the Lichess export before release'
    elif a.csv:
        puzzles = select(read_rows(a.csv))
        source = 'Lichess puzzle database, https://database.lichess.org/#puzzles'
    else:
        ap.error('give a CSV path or --sample')
    for p in puzzles:  # final check: solution ends on the solver's move, all legal
        validate(p['fen'], p['moves'])
    out = {
        'source': source,
        'license': 'CC0',
        'generated': a.date or datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        'puzzles': puzzles,
    }
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')
    by = {}
    for p in puzzles:
        by[p['difficulty']] = by.get(p['difficulty'], 0) + 1
    print(f'{len(puzzles)} puzzles -> {a.out}: {by}; promotions: {sum(has_promo(p["moves"]) for p in puzzles)}', file=sys.stderr)


if __name__ == '__main__':
    main()
