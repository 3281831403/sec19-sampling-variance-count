"""Deterministic benchmark for sec19-sampling-variance-count.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sampvar as mod

QUALITY_MIN = 0.9
SIZE_MAX = 800

def make_workload(seed, segments=30, records=560, queries=64, profile="base"):
    rnd = random.Random(seed)
    samples = []
    for _ in range(records):
        segment = rnd.randrange(segments)
        if profile == "edge":
            value = rnd.choice([0, 7, 8, 15, 56, 63])
        elif profile == "narrow":
            value = rnd.randrange(8)
        else:
            value = rnd.randrange(64)
        samples.append((segment, value))
    for segment in range(segments):
        samples.append((segment, rnd.randrange(64)))
    qs = [rnd.randrange(segments) for _ in range(queries)]
    sums = {}
    counts = {}
    for segment, value in samples:
        sums[segment] = sums.get(segment, 0) + value
        counts[segment] = counts.get(segment, 0) + 1
    truth = [sums[segment] / counts[segment] for segment in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if abs(pred - want) <= 4.0)
    return hits / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and 0.0 <= value <= 64.0, "invalid shard mean"


SCENES = {
    "small": {'segments': 4, 'records': 80},
    "large": {'segments': 40, 'records': 1200, 'profile': 'edge'},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
