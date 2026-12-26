"""Scale an exported v3 NNUE and calibrate each output bias on 16,000 self-play positions.

    python tools/nnue/scale_net.py --net nets/nags.nnue --factor 0.8 --data data/selfplay.bin --out runs/n8_08.nnue

Use binary shards. A factor of 1 copies the network exactly and needs no data.
"""

import argparse
import math
import os
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_error  # noqa: E402
import train  # noqa: E402

POSITIONS = 16_000
I32 = torch.iinfo(torch.int32)


def scores(total):
    return torch.div(total * train.SCALE, train.QA * train.QB, rounding_mode="trunc")


def best_bias(total, bias, target):
    """Find the nearest attainable mean after both integer divisions. Prefer the rounded bias in a tie."""
    def error(b):
        return scores(total + b).sum().item() - target

    # The sum of engine scores increases monotonically with bias. Find the
    # two adjacent integer biases bracketing the target, even across zero.
    lo, hi = I32.min, I32.max
    while lo < hi:
        mid = (lo + hi) // 2
        if error(mid) < 0:
            lo = mid + 1
        else:
            hi = mid
    return min((bias, lo, max(I32.min, lo - 1)), key=lambda b: abs(error(b)))


def calibrate(net, weights, biases, factor, records):
    original, scaled, buckets = [], [], []
    for batch in torch.from_numpy(records).split(512):
        args = train.tensors(*train.decode(batch), torch.arange(len(batch)), 1.0, net.buckets)[:4]
        bucket = args[3]
        buckets.append(bucket)
        original.append(scores(net.output_sum(*args, net.out_w) + net.out_b[bucket]))
        scaled.append(net.output_sum(*args, weights))
    original, scaled, buckets = map(torch.cat, (original, scaled, buckets))
    for k in range(net.buckets):
        mask = buckets == k
        total = scaled[mask]
        if not len(total):
            print(f"bucket {k}: no sample, keeping rounded bias", file=sys.stderr)
            continue
        target = factor * original[mask].sum().item()
        before = int(biases[k])
        after = best_bias(total, before, target)
        biases[k] = after
        residual = (scores(total + after).sum().item() - target) / len(total)
        print(f"bucket {k}: {len(total)} positions, bias {before} -> {after}, mean error {residual:+.4f} cp")


def scale(path, factor, data, seed):
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be finite and positive")
    raw = Path(path).read_bytes()
    if len(raw) < 92 or raw[:12] != train.MAGIC + struct.pack("<I", 3):
        raise ValueError("expected a version 3 NAGS NNUE file")
    hidden, buckets, kings, flags = struct.unpack_from("<4I", raw, 12)
    offset = 92 + 2 * hidden * (kings * train.FEATURES + 1)
    if not (hidden and 1 <= buckets <= train.MAX_BUCKETS and 1 <= kings <= train.MAX_KING_BUCKETS
            and flags <= 3 and max(raw[28:92]) < kings and len(raw) == offset + buckets * (4 * hidden + 4)):
        raise ValueError("invalid v3 network dimensions, layout or size")

    net = quant_error.IntegerNet(path)
    weights = (net.out_w.double() * factor).round()
    biases = (net.out_b.double() * factor).round()
    if weights.abs().max() > 128:
        raise ValueError("scaled output weight exceeds ±128")
    if biases.min() < I32.min or biases.max() > I32.max:
        raise ValueError("scaled output bias exceeds int32")
    if factor == 1:
        return raw
    if not data:
        raise ValueError("--data is required for calibration")
    records = quant_error.positions(train.expand_paths(data), POSITIONS, seed)
    if len(records) < POSITIONS:
        raise ValueError(f"calibration needs {POSITIONS} self-play positions")
    weights, biases = weights.long(), biases.long()
    calibrate(net, weights, biases, factor, records)
    return raw[:offset] + weights.numpy().astype("<i2").tobytes() + biases.numpy().astype("<i4").tobytes()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=float, required=True)
    ap.add_argument("--data", nargs="+", help="32-byte binary record files")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        if os.path.exists(args.out):
            ap.error(f"{args.out} already exists")
        result = scale(args.net, args.factor, args.data, args.seed)
        with open(args.out, "xb") as out:
            out.write(result)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
