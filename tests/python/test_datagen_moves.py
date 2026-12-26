"""A shard's move log contains the full games, including positions absent from the training records."""

import sys
from pathlib import Path

import chess
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nnue"))
import rescore  # noqa: E402
import shards  # noqa: E402
from test_datagen_book import START  # noqa: E402
from test_datagen_shards import _datagen, _run  # noqa: E402

pytestmark = pytest.mark.skipif(_datagen() is None, reason="nags_datagen not built")
ARGS = ["--first-game", 73, "--games", 5, "--record-state", "on", "--random-plies", 5]
LOG = ["--move-log", "on"]


def _files(out):
    return out, Path(str(out) + ".moves"), Path(str(out) + ".games")


def _contents(out):
    return tuple(path.read_bytes() for path in _files(out))


@pytest.mark.parametrize("black,threads", [(False, 1), (True, 3)])
def test_replay_every_record(tmp_path, black, threads):
    out = tmp_path / "games.bin"
    args = [*ARGS, "--threads", threads]
    if black:
        book = tmp_path / "black.epd"
        book.write_text(START + "\n")
        args += ["--book", book]
    _run(out, *args, *LOG)
    data, moves, index = _contents(out)
    assert shards.check([str(out)], verify="all") == []
    _, games = shards.read_index(out)
    lines = moves.decode("ascii").splitlines()
    assert len(games) == len(lines) == 5 and moves.endswith(b"\n")
    assert {g.number for g in games} == set(range(73, 78))
    for game, line in zip(games, lines):
        number, fen, uci = line.split("\t")
        assert int(number) == game.number
        assert fen == (START + " 0 1" if black else chess.STARTING_FEN)
        board = chess.Board(fen)
        positions = {}
        for ply, move in enumerate(uci.split()):
            if ply >= 5:  # random opening plies are never training positions
                positions[board.fullmove_number, board.turn] = board.fen()
            board.push_uci(move)
        assert game.records > 0
        for pos in range(game.offset, game.offset + game.bytes, 32):
            rec = data[pos : pos + 32]
            key = (int.from_bytes(rec[30:32], "little"), rec[27] == 0)
            assert positions.pop(key) == rescore.record_fen(rec)
    if threads == 1:  # multiple workers can finish the same games in a different order
        plain = tmp_path / "plain.bin"
        _run(plain, *args)
        assert not _files(plain)[1].exists()
        assert (plain.read_bytes(), _files(plain)[2].read_bytes()) == (data, index)


def test_interrupted_writes_resume_to_identical_files(tmp_path):
    full = tmp_path / "full.bin"
    _run(full, *ARGS, *LOG)
    data, moves, index = _contents(full)
    start = shards.read_index(full)[1][-1].offset
    before_moves = moves[:moves.rindex(b"\n", 0, -1) + 1]
    before_index = index[:index.rindex(b"\n", 0, -1) + 1]
    cuts = [
        (data[:start + 1], before_moves, before_index),  # writing records
        (data, before_moves, before_index),             # before the moves
        (data, moves[:-4], before_index),               # partial move
        (data, moves, before_index),                    # before the index
        (data, moves, index[:-1]),                      # index lacks the newline
        (data, moves[:-1], index),                      # index made it to disk but the log did not
        (data, before_moves, index),                    # whole last line missing
        (data[:-1], moves, index),                      # records short despite both complete lines
    ]
    for i, cut in enumerate(cuts):
        part = tmp_path / f"stop{i}.bin"
        for path, content in zip(_files(part), cut):
            path.write_bytes(content)
        run = _run(part, *ARGS, *LOG)
        assert "4 already written, 1 to play" in run.stderr
        assert _contents(part) == (data, moves, index)


def test_move_log_settings_and_mismatches_are_safe(tmp_path):
    out = tmp_path / "games.bin"
    assert _run(out, *LOG, check=False).returncode == 2
    assert _run(out, *ARGS, "--move-log", "yes", check=False).returncode == 2
    assert not out.exists()
    _run(out, *ARGS, *LOG)
    saved = _contents(out)
    assert _run(out, *ARGS, check=False).returncode == 2
    assert _contents(out) == saved
    log = _files(out)[1]
    log.write_bytes(b"999" + saved[1])
    broken = _contents(out)
    assert _run(out, *ARGS, *LOG, check=False).returncode == 2
    assert _contents(out) == broken
    log.unlink()
    assert _run(out, *ARGS, *LOG, check=False).returncode == 2
    assert not log.exists() and out.read_bytes() == saved[0] and _files(out)[2].read_bytes() == saved[2]
