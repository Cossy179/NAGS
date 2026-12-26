"""Output scaling of the exported v3 network, measured through the engine's eval command."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nnue"))
import rescore  # noqa: E402
import scale_net  # noqa: E402
import train  # noqa: E402
from test_datagen_shards import _datagen  # noqa: E402
from test_nnue import _engine  # noqa: E402

NET = ROOT / "nets" / "nags.nnue"


def test_identity_and_no_overwrite(tmp_path):
    copy = tmp_path / "copy.nnue"
    args = ["--net", str(NET), "--factor", "1", "--out", str(copy)]
    scale_net.main(args)
    assert copy.read_bytes() == NET.read_bytes()
    with pytest.raises(SystemExit):
        scale_net.main(args)
    assert copy.read_bytes() == NET.read_bytes()


def test_limits_and_format(tmp_path):
    with pytest.raises(ValueError, match="128"):
        scale_net.scale(NET, 1.1, [], 1)
    for factor in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="factor"):
            scale_net.scale(NET, factor, [], 1)
    bad = tmp_path / "bad.nnue"
    raw = NET.read_bytes()
    for content in (raw[:8] + b"\x04" + raw[9:], raw[:-1], raw + b"x"):
        bad.write_bytes(content)
        with pytest.raises(ValueError):
            scale_net.scale(bad, 1, [], 1)


def _eval(path, fens):
    cmds = f"setoption name EvalFile value {path}\n" + "".join(f"position fen {f}\neval\n" for f in fens)
    lines = subprocess.run([str(_engine())], input=cmds, capture_output=True, text=True, timeout=60,
                           check=True).stdout.splitlines()
    values = [int(line.split()[3]) for line in lines if line.startswith("info string eval")]
    assert len(values) == len(fens)
    return np.array(values)


@pytest.mark.skipif(not _datagen() or not _engine(), reason="nags_datagen and nags_enhanced needed")
def test_engine_scaling(tmp_path):
    data, out = tmp_path / "sample.bin", tmp_path / "scaled.nnue"
    subprocess.run([str(_datagen()), "--out", str(data), "--games", "20", "--nodes", "150", "--seed", "829",
                    "--record-state", "on"], check=True, timeout=120)
    sample = np.fromfile(data, np.uint8).reshape(-1, 32)
    with pytest.raises(ValueError, match="16000"):
        scale_net.scale(NET, 0.8, [str(data)], 1)
    # Repeat a small deterministic sample to keep this test quick.
    calibration = np.resize(sample, (16_000, 32))
    calibration.tofile(data)
    scale_net.main(["--net", str(NET), "--out", str(out), "--factor", "0.8", "--data", str(data)])
    weights = train.read_net(NET)[2]
    assert np.array_equal(train.read_net(out)[2], np.rint(0.8 * weights))
    assert out.read_bytes()[:-2 * weights.size - 32] == NET.read_bytes()[:-2 * weights.size - 32]
    fens = [rescore.record_fen(r) for r in sample]
    errors = np.resize(_eval(out, fens) - 0.8 * _eval(NET, fens), 16_000)
    pieces = [bin(int.from_bytes(r[:8], "little")).count("1") for r in calibration]
    buckets = train.bucket_of(np.array(pieces), 8)
    assert set(buckets) == set(range(8))
    for k in range(8):
        assert abs(errors[buckets == k].mean()) < 0.05
    assert np.abs(errors).mean() < 10
