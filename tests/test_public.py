"""Public acceptance tests for sec19-sampling-variance-count.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_shard_means():
    assert_balanced(1901, segments=30, records=560)


def test_edge_value_samples():
    assert_balanced(1902, segments=40, records=900, profile='edge')


def test_narrow_value_samples():
    assert_balanced(1903, segments=16, records=420, profile='narrow')


def test_summary_roundtrip():
    workload = make_workload(1904, segments=36, records=720)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_many_shards():
    assert_balanced(1905, segments=24, records=800)

