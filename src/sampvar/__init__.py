"""Bounded shard summary (initial implementation).

Only a fixed number of shards are summarized; samples of later shards are
ignored and queries for them fall back to zero.  Small shard counts are exact.
"""

import struct

_MAGIC = b"SV1"
_CAPACITY = 6
_BINS = 8


def fit(samples):
    histograms = {}
    order = []
    for segment, value in samples:
        segment = int(segment)
        bucket = int(value) // 8
        if segment in histograms:
            histograms[segment][bucket] += 1
        elif len(order) < _CAPACITY:
            row = [0] * _BINS
            row[bucket] = 1
            histograms[segment] = row
            order.append(segment)
    return {"segments": order, "rows": [histograms[segment] for segment in order]}


def score(model, queries):
    table = {segment: row for segment, row in zip(model["segments"], model["rows"])}
    out = []
    for query in queries:
        row = table.get(int(query))
        if not row:
            out.append(0.0)
            continue
        total = 0.0
        count = 0
        for bucket, hits in enumerate(row):
            total += hits * (8 * bucket + 3.5)
            count += hits
        out.append(total / count if count else 0.0)
    return out


def serialize(model):
    body = bytearray()
    body.extend(struct.pack(">B", len(model["segments"])))
    for segment, row in zip(model["segments"], model["rows"]):
        body.extend(struct.pack(">H", segment))
        for hits in row:
            body.extend(struct.pack(">H", hits))
    return _MAGIC + bytes(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported sample summary format")
    count = data[3]
    segments = []
    rows = []
    offset = 4
    for _ in range(count):
        segment = struct.unpack(">H", data[offset:offset + 2])[0]
        offset += 2
        row = []
        for _ in range(_BINS):
            row.append(struct.unpack(">H", data[offset:offset + 2])[0])
            offset += 2
        segments.append(segment)
        rows.append(row)
    return {"segments": segments, "rows": rows}
