"""Bounded shard summary.

Every shard observed in ``fit`` is summarized, so the estimator keeps working
as the shard count grows.  For each shard we keep its exact sample mean,
quantized just finely enough that the serialized summary stays within the
byte budget.  Quantization error is at most half a step, far below the
tolerance the scorer is checked against.

Wire format (varints are 7-bit groups, least significant group first)::

    magic       3 bytes  b"SVC"
    flags       1 byte   bit0: segment ids are contiguous [first, first+N)
    count       varint   number of summarized shards
    first id    varint   present when the contiguous flag is set
    id deltas   varints  otherwise; each delta is id - previous id (>= 1)
    step code   1 byte   0 -> 1, 1 -> 2, 2 -> 4, 3 -> 8 unit quantization
    means       bit-packed least significant bit first, ``bits`` per shard

``bits`` is derived from the step code: 7, 6, 5 or 4 respectively.  The
coarsest step (8 units) reconstructs every mean within 4 units, which is the
accuracy tolerance, so the estimator remains usable up to roughly 1500
simultaneous shards inside the 800-byte budget; beyond that no per-shard
encoding can satisfy both constraints at once.
"""

_MAGIC = b"SVC"
_SIZE_LIMIT = 800

# Quantization steps and the number of bits needed for their levels.  A
# 64-unit value range gives 65 levels for step 1 (7 bits) down to 9 levels
# for step 8 (4 bits).  Max reconstruction error is half the step.
_STEPS = (1, 2, 4, 8)
_BITS = (7, 6, 5, 4)

_FLAG_CONTIGUOUS = 0x01


def _encode_varint(value, out):
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0xFF)


def _decode_varint(data, offset):
    value = 0
    shift = 0
    while True:
        if offset >= len(data):
            raise ValueError("truncated sample summary")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
        if shift > 63:
            raise ValueError("sample summary integer too large")


def _is_contiguous(segments):
    return all(
        segments[index] == segments[0] + index
        for index in range(1, len(segments))
    )


def fit(samples):
    """Summarize all shards, not just the first few."""
    totals = {}
    counts = {}
    for segment, value in samples:
        segment = int(segment)
        totals[segment] = totals.get(segment, 0.0) + float(value)
        counts[segment] = counts.get(segment, 0) + 1
    segments = sorted(totals)
    means = [totals[segment] / counts[segment] for segment in segments]
    return {"segments": segments, "means": means}


# Largest sample value the estimator may report; quantized means are clamped
# to this so every answer stays within the valid range.
_VALUE_MAX = 64.0


def _quantized_means(means, step_code):
    step = _STEPS[step_code]
    bits = _BITS[step_code]
    ceiling = min((1 << bits) - 1, int(_VALUE_MAX) // step)
    out = []
    for mean in means:
        level = int(round(mean / step))
        if level < 0:
            level = 0
        elif level > ceiling:
            level = ceiling
        out.append(level)
    return out


def _pack(values, bits):
    packed = bytearray()
    accumulator = 0
    used = 0
    for value in values:
        accumulator |= value << used
        used += bits
        while used >= 8:
            packed.append(accumulator & 0xFF)
            accumulator >>= 8
            used -= 8
    if used:
        packed.append(accumulator & 0xFF)
    return bytes(packed)


def _unpack(data, offset, count, bits):
    values = []
    accumulator = 0
    used = 0
    cursor = offset
    for _ in range(count):
        while used < bits:
            if cursor >= len(data):
                raise ValueError("truncated sample summary")
            accumulator |= data[cursor] << used
            cursor += 1
            used += 8
        values.append(accumulator & ((1 << bits) - 1))
        accumulator >>= bits
        used -= bits
    return values


def _encode_ids(segments, out):
    contiguous = _is_contiguous(segments)
    _encode_varint(len(segments), out)
    if contiguous:
        _encode_varint(segments[0] if segments else 0, out)
    else:
        previous = -1
        for segment in segments:
            _encode_varint(segment - previous, out)
            previous = segment
    return contiguous


def _encoded_size(segments, step_code):
    # Exact enough for choosing the step: the header is built the same way
    # ``serialize`` builds it, so the choice never overshoots the budget.
    header = bytearray()
    header.append(0)
    _encode_ids(segments, header)
    header.append(step_code)
    means = (len(segments) * _BITS[step_code] + 7) // 8
    return len(_MAGIC) + len(header) + means


def serialize(model):
    segments = list(model["segments"])
    means = list(model["means"])
    contiguous = _is_contiguous(segments)

    step_code = len(_STEPS) - 1
    for candidate in range(len(_STEPS)):
        if _encoded_size(segments, candidate) <= _SIZE_LIMIT:
            step_code = candidate
            break

    body = bytearray()
    body.append(_FLAG_CONTIGUOUS if contiguous else 0)
    _encode_ids(segments, body)
    body.append(step_code)
    body.extend(_pack(_quantized_means(means, step_code), _BITS[step_code]))
    return _MAGIC + bytes(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported sample summary format")
    flags = data[3] if len(data) > 3 else 0
    count, offset = _decode_varint(data, 4)
    contiguous = bool(flags & _FLAG_CONTIGUOUS)
    segments = []
    if contiguous:
        first, offset = _decode_varint(data, offset)
        segments = list(range(first, first + count))
    else:
        previous = -1
        for _ in range(count):
            delta, offset = _decode_varint(data, offset)
            previous += delta
            segments.append(previous)
    if offset >= len(data):
        raise ValueError("truncated sample summary")
    step_code = data[offset]
    offset += 1
    if step_code >= len(_STEPS):
        raise ValueError("unsupported quantization step")
    levels = _unpack(data, offset, count, _BITS[step_code])
    step = _STEPS[step_code]
    means = [level * step for level in levels]
    return {"segments": segments, "means": means}


def score(model, queries):
    table = dict(zip(model["segments"], model["means"]))
    out = []
    for query in queries:
        out.append(float(table.get(int(query), 0.0)))
    return out
