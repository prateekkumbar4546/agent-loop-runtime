"""KV cache quantization scale and rounding contracts.

Quantizing a KV cache trades bytes for numeric error, and
the trade is decided less by the bit width than by where
the scales sit. Keys and values fail differently. Key
outliers tend to live in fixed channels: the same few
channels run large for every token, so one scale per token
is set by the outlier channel and every quiet channel in
that token is rounded on a grid sized for the outlier.
Value outliers tend to live in fixed tokens: a few tokens
run large across all channels, so one scale per channel
is set by the outlier token and every quiet token is
rounded on a grid sized for it. A uniform scheme picks
one of those failures. The asymmetric scheme used by
several published KV quantizers, per channel scales for
keys and per token scales for values, avoids both, at the
price of needing a whole block of keys before the channel
scales exist. Per group scales, one scale for each group
of channels inside a token, sit between the two and pay
for it in scale storage.

This module makes that trade executable before deployment.
It is accounting, not serving: no model, no GPU, and no
network. The caller supplies key and value matrices for a
block of tokens (tokens by channels, same shape for both,
as in one attention head) and a bit width. Quantization
is symmetric: codes run from ``-qmax`` to ``qmax`` where
``qmax`` is ``2 ** (bits - 1) - 1``, zero maps to code
zero exactly, and each scale group gets
``scale = clip_bound / qmax`` where ``clip_bound`` is
``clip_ratio`` times the largest absolute value in the
group. Rounding is round half away from zero, stated
here because engines differ and the error bound depends
on it only at the tie. All arithmetic is exact rational
arithmetic: inputs are converted to fractions (floats
through their decimal spelling, so 0.1 means one tenth),
scales and dequantized values are fractions, and the
error figures are exact before they are rounded for
display. Five policies replay the same blocks:

- ``per_tensor``: one scale for all keys, one for all
  values. The cheapest scale storage and the coarsest
  grid whenever any outlier exists.
- ``per_token``: one scale per token row, for keys and
  values alike. Streams token by token, and inherits the
  key channel outlier failure.
- ``per_channel``: one scale per channel column, for
  keys and values alike. Fixes key channel outliers,
  inherits the value token outlier failure, and cannot
  finalize a scale until the block is complete.
- ``k_channel_v_token``: per channel scales for keys,
  per token scales for values. The asymmetric scheme.
- ``per_group``: one scale per group of ``group_size``
  channels inside each token, for keys and values alike.
  Finer grids, more scales to store and load.

Two guarantees are checked, not assumed. First, every
unclipped element satisfies ``|error| <= scale / 2``
exactly, because rounding to the nearest grid point
cannot do worse; plans count bound violations and the
count is zero by construction unless the arithmetic is
wrong. Second, clipping is accounted separately: an
element whose absolute value exceeds the clip bound is
clamped to the end code, its error can exceed
``scale / 2``, and plans report how many elements were
clipped, what fraction that is, and the largest clipped
error, so a clip ratio that buys a finer grid for the
bulk by sacrificing the outliers shows both sides of the
purchase. Plans also report mean and maximum absolute
error overall and split by keys and values (the split is
where the asymmetry shows), root mean square error,
stored bytes split into codes and scales against a
two byte per element baseline, and the compression ratio
that split actually delivers once scales are paid for.
``KVQuantContract`` bounds mean error, maximum error,
clipped fraction, and bound violations from above and
compression ratio from below, names every bound that
broke, and rejects an empty contract.
``choose_policy`` keeps policies passing the contract and
picks the lowest mean error, then the lowest maximum
error, then the highest compression, then the earlier
candidate, returning no policy when none pass.

``quantize_matrix`` and ``verify_quantized`` expose the
same arithmetic for one matrix at a time. Verification
recomputes the scales and codes a matrix should have
produced under a stated scheme and compares them against
a supplied quantized form, so a tampered code, a scale
copied from another block, an out of range code, or
clipping that was applied but not declared shows up as a
named violation instead of a silent quality drop. The
verdict is ``pass``, ``fail``, or ``unknown``: an empty
matrix, or fewer elements than a caller stated minimum,
is thin evidence and reads ``unknown`` rather than
passing by vacuity.

Model limits, stated plainly:

- Symmetric quantization only. Asymmetric schemes with a
  zero point, nonuniform codebooks, rotation or
  Hadamard transforms before quantizing, and residual or
  two level schemes are not modelled. Where the value
  distribution is lopsided, a zero point would change
  the numbers.
- Error is numeric error in the stored keys and values,
  not attention output error and not task quality. How
  key error propagates through the softmax depends on
  the queries, which this module never sees. A contract
  on mean error is a deployment gate, not a quality
  measurement.
- Scales are exact fractions here and two bytes each in
  the storage accounting. A real engine stores scales in
  half precision, which perturbs every grid slightly,
  and packs sub byte codes with alignment rules this
  accounting rounds up to whole bytes only.
- Per channel scales are computed over the whole block
  the caller supplies. Streaming a block token by token
  needs either a delay until the block fills or a
  running scale update, and neither the delay nor the
  update error is priced here.
- One head shaped block at a time. Layer to layer and
  head to head sensitivity, mixed precision across
  layers, and keeping the first or last tokens in full
  precision are deployment choices outside this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "KV_QUANT_POLICIES",
    "KV_QUANT_SCHEMES",
    "KVQuantContract",
    "KVQuantPlan",
    "KVQuantPlanner",
    "KVQuantPolicyChoice",
    "KVQuantReport",
    "KVQuantRequest",
    "PlannedQuantBlock",
    "QuantVerification",
    "QuantizedMatrix",
    "quantize_matrix",
    "verify_quantized",
]

KV_QUANT_SCHEMES = (
    "per_tensor",
    "per_token",
    "per_channel",
    "per_group",
)

KV_QUANT_POLICIES = (
    "per_tensor",
    "per_token",
    "per_channel",
    "k_channel_v_token",
    "per_group",
)

# Which scheme each policy applies to keys and to values.
_POLICY_SCHEMES = {
    "per_tensor": ("per_tensor", "per_tensor"),
    "per_token": ("per_token", "per_token"),
    "per_channel": ("per_channel", "per_channel"),
    "k_channel_v_token": ("per_channel", "per_token"),
    "per_group": ("per_group", "per_group"),
}

_BASELINE_BYTES_PER_ELEMENT = 2


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_number(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(
            value, (int, float, Fraction)):
        raise ValueError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _to_fraction(name: str, value) -> Fraction:
    _check_number(name, value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    # Floats convert through their decimal spelling, so a
    # caller who wrote 0.1 gets one tenth exactly rather
    # than the binary expansion of the nearest double.
    return Fraction(str(value))


def _check_bits(bits) -> None:
    _check_int("bits", bits, positive=True)
    if bits < 2 or bits > 16:
        raise ValueError("bits must be between 2 and 16")


def _check_clip_ratio(clip_ratio) -> Fraction:
    ratio = _to_fraction("clip_ratio", clip_ratio)
    if ratio <= 0 or ratio > 1:
        raise ValueError(
            "clip_ratio must be greater than 0 and at most 1")
    return ratio


def _qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def _round_half_away(value: Fraction) -> int:
    """Round to the nearest integer, ties away from zero."""
    if value >= 0:
        return math.floor(value + Fraction(1, 2))
    return -math.floor(-value + Fraction(1, 2))


def _validate_matrix(name: str, matrix, *,
                     allow_empty: bool = False):
    """Return the matrix as rows of exact fractions."""
    try:
        rows = [tuple(row) for row in matrix]
    except TypeError:
        raise ValueError(
            f"{name} must be a sequence of rows") from None
    if not rows:
        if allow_empty:
            return ()
        raise ValueError(f"{name} must have at least one token row")
    width = len(rows[0])
    if width == 0:
        if allow_empty:
            return ()
        raise ValueError(f"{name} must have at least one channel")
    converted = []
    for row in rows:
        if len(row) != width:
            raise ValueError(
                f"{name} rows must all have the same width")
        converted.append(tuple(
            _to_fraction(f"{name} element", value)
            for value in row))
    return tuple(converted)


def _group_count(scheme: str, tokens: int, channels: int,
                 group_size: int) -> int:
    if scheme == "per_tensor":
        return 1
    if scheme == "per_token":
        return tokens
    if scheme == "per_channel":
        return channels
    return tokens * math.ceil(channels / group_size)


def _group_index(scheme: str, token: int, channel: int,
                 channels: int, group_size: int) -> int:
    if scheme == "per_tensor":
        return 0
    if scheme == "per_token":
        return token
    if scheme == "per_channel":
        return channel
    groups_per_token = math.ceil(channels / group_size)
    return token * groups_per_token + channel // group_size


@dataclass(frozen=True)
class QuantizedMatrix:
    """Codes and scales for one quantized matrix.

    ``scales`` is indexed by the scheme group of each
    element: one scale for per tensor, one per token row,
    one per channel column, or one per channel group
    inside each token. ``clip_ratio`` records the clipping
    the scales were computed under, so verification can
    tell declared clipping from silent clipping.
    """

    scheme: str
    bits: int
    group_size: int
    clip_ratio: Fraction
    codes: tuple[tuple[int, ...], ...]
    scales: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if self.scheme not in KV_QUANT_SCHEMES:
            raise ValueError(
                f"scheme must be one of {KV_QUANT_SCHEMES}, "
                f"got {self.scheme!r}")
        _check_bits(self.bits)
        _check_int("group_size", self.group_size, positive=True)
        object.__setattr__(
            self, "clip_ratio",
            _check_clip_ratio(self.clip_ratio))
        try:
            codes = tuple(tuple(row) for row in self.codes)
        except TypeError:
            raise ValueError(
                "codes must be a sequence of rows") from None
        for row in codes:
            for code in row:
                if isinstance(code, bool) or not isinstance(
                        code, int):
                    raise ValueError("codes must be integers")
        if codes:
            width = len(codes[0])
            if any(len(row) != width for row in codes):
                raise ValueError(
                    "codes rows must all have the same width")
        object.__setattr__(self, "codes", codes)
        scales = tuple(
            _to_fraction("scale", scale)
            for scale in self.scales)
        if any(scale < 0 for scale in scales):
            raise ValueError("scales must not be negative")
        object.__setattr__(self, "scales", scales)

    @property
    def tokens(self) -> int:
        return len(self.codes)

    @property
    def channels(self) -> int:
        return len(self.codes[0]) if self.codes else 0

    def scale_for(self, token: int, channel: int) -> Fraction:
        index = _group_index(
            self.scheme, token, channel, self.channels,
            self.group_size)
        return self.scales[index]

    def dequantize(self) -> tuple[tuple[Fraction, ...], ...]:
        """Exact dequantized values, code times scale."""
        return tuple(
            tuple(
                self.codes[token][channel]
                * self.scale_for(token, channel)
                for channel in range(self.channels))
            for token in range(self.tokens))


def _group_members(scheme: str, tokens: int, channels: int,
                   group_size: int):
    """Element positions grouped by scale, in scale order."""
    groups = [[] for _ in range(
        _group_count(scheme, tokens, channels, group_size))]
    for token in range(tokens):
        for channel in range(channels):
            index = _group_index(
                scheme, token, channel, channels, group_size)
            groups[index].append((token, channel))
    return groups


def _quantize_and_measure(rows, scheme: str, bits: int,
                          group_size: int,
                          clip_ratio: Fraction,
                          is_key: bool | None = None):
    """Quantize rows and measure exact error in one pass.

    Inside a scale group every value shares a common
    denominator, so codes and errors are integer
    arithmetic: with integer values v, group peak P, clip
    ratio a/b, and code limit qmax, the code rounds
    v*b*qmax/(a*P) half away from zero and the absolute
    error numerator is |v*b*qmax - code*a*P| over a group
    denominator. Sums become one fraction per group
    instead of one per element, which keeps exactness
    affordable on block sized inputs. Groups whose common
    denominator explodes fall back to per element
    fractions.
    """
    tokens = len(rows)
    channels = len(rows[0]) if rows else 0
    qmax = _qmax(bits)
    clip_num = clip_ratio.numerator
    clip_den = clip_ratio.denominator
    groups = _group_members(scheme, tokens, channels,
                            group_size)
    codes = [[0] * channels for _ in range(tokens)]
    scales = [Fraction(0)] * len(groups)
    totals = _Totals()
    totals.scale_count = len(groups)
    for index, members in enumerate(groups):
        values = [rows[token][channel]
                  for token, channel in members]
        common = 1
        for value in values:
            common = math.lcm(common, value.denominator)
            if common > 10 ** 15:
                break
        if common > 10 ** 15:
            scale = _measure_group_fractions(
                rows, members, values, codes, totals,
                qmax, clip_ratio, is_key)
            scales[index] = scale
            continue
        integers = [
            value.numerator * (common // value.denominator)
            for value in values]
        peak = max((abs(v) for v in integers), default=0)
        if peak:
            scales[index] = Fraction(
                clip_num * peak, clip_den * common * qmax)
        error_denominator = common * clip_den * qmax
        error_num_sum = 0
        squared_num_sum = 0
        max_num = 0
        clipped_max_num = 0
        for (token, channel), integer in zip(
                members, integers):
            if peak == 0:
                code = 0
                error_num = 0
            else:
                numerator = integer * clip_den * qmax
                denominator = clip_num * peak
                magnitude = (
                    (2 * abs(numerator) + denominator)
                    // (2 * denominator))
                code = magnitude if numerator >= 0 else -magnitude
                code = max(-qmax, min(qmax, code))
                error_num = abs(
                    numerator - code * clip_num * peak)
            codes[token][channel] = code
            error_num_sum += error_num
            squared_num_sum += error_num * error_num
            if error_num > max_num:
                max_num = error_num
            totals.elements += 1
            if is_key is True:
                totals.key_elements += 1
            elif is_key is False:
                totals.value_elements += 1
            if integer == 0:
                totals.zero_elements += 1
                if code == 0:
                    totals.zero_preserved += 1
            if peak and abs(integer) * clip_den > clip_num * peak:
                totals.clipped += 1
                if error_num > clipped_max_num:
                    clipped_max_num = error_num
            elif peak and 2 * error_num > clip_num * peak:
                totals.bound_violations += 1
        error_sum = Fraction(error_num_sum, error_denominator)
        totals.error_sum += error_sum
        totals.squared_error_sum += Fraction(
            squared_num_sum,
            error_denominator * error_denominator)
        group_max = Fraction(max_num, error_denominator)
        if group_max > totals.max_error:
            totals.max_error = group_max
        clipped_max = Fraction(
            clipped_max_num, error_denominator)
        if clipped_max > totals.clipped_max_error:
            totals.clipped_max_error = clipped_max
        if is_key is True:
            totals.key_error_sum += error_sum
            if group_max > totals.key_max_error:
                totals.key_max_error = group_max
        elif is_key is False:
            totals.value_error_sum += error_sum
            if group_max > totals.value_max_error:
                totals.value_max_error = group_max
    quantized = QuantizedMatrix(
        scheme=scheme, bits=bits, group_size=group_size,
        clip_ratio=clip_ratio,
        codes=tuple(tuple(row) for row in codes),
        scales=tuple(scales))
    return quantized, totals


def _measure_group_fractions(rows, members, values, codes,
                             totals, qmax, clip_ratio,
                             is_key) -> Fraction:
    """Per element fraction path for awkward denominators."""
    peak = max((abs(v) for v in values), default=Fraction(0))
    # An all zero group gets scale zero, so every code in
    # it is zero and dequantization is exact.
    scale = clip_ratio * peak / qmax if peak else Fraction(0)
    clip_bound = scale * qmax
    for (token, channel), value in zip(members, values):
        if scale == 0:
            code = 0
        else:
            code = max(-qmax, min(
                qmax, _round_half_away(value / scale)))
        codes[token][channel] = code
        error = abs(value - code * scale)
        totals.elements += 1
        totals.error_sum += error
        totals.squared_error_sum += error * error
        if error > totals.max_error:
            totals.max_error = error
        if is_key is True:
            totals.key_elements += 1
            totals.key_error_sum += error
            if error > totals.key_max_error:
                totals.key_max_error = error
        elif is_key is False:
            totals.value_elements += 1
            totals.value_error_sum += error
            if error > totals.value_max_error:
                totals.value_max_error = error
        if value == 0:
            totals.zero_elements += 1
            if code == 0:
                totals.zero_preserved += 1
        if abs(value) > clip_bound:
            totals.clipped += 1
            if error > totals.clipped_max_error:
                totals.clipped_max_error = error
        elif error > scale / 2:
            totals.bound_violations += 1
    return scale


def _quantize_rows(rows, scheme: str, bits: int,
                   group_size: int,
                   clip_ratio: Fraction) -> QuantizedMatrix:
    quantized, _totals = _quantize_and_measure(
        rows, scheme, bits, group_size, clip_ratio)
    return quantized


def quantize_matrix(matrix, *, scheme: str = "per_token",
                    bits: int = 8, group_size: int = 32,
                    clip_ratio=1) -> QuantizedMatrix:
    """Quantize one matrix under a stated scheme, exactly."""
    if scheme not in KV_QUANT_SCHEMES:
        raise ValueError(
            f"scheme must be one of {KV_QUANT_SCHEMES}, "
            f"got {scheme!r}")
    _check_bits(bits)
    _check_int("group_size", group_size, positive=True)
    ratio = _check_clip_ratio(clip_ratio)
    rows = _validate_matrix("matrix", matrix)
    return _quantize_rows(rows, scheme, bits, group_size, ratio)


@dataclass(frozen=True)
class QuantVerification:
    """Verdict on a supplied quantized matrix.

    ``verdict`` is ``pass``, ``fail``, or ``unknown``.
    ``unknown`` means the evidence was too thin to judge:
    an empty matrix, or fewer checked elements than the
    caller minimum. It is never a pass by vacuity.
    """

    verdict: str
    violations: tuple[str, ...]
    checked_elements: int
    clipped_elements: int
    bound_violations: int
    max_abs_error: float

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "violations": list(self.violations),
            "checked_elements": self.checked_elements,
            "clipped_elements": self.clipped_elements,
            "bound_violations": self.bound_violations,
            "max_abs_error": self.max_abs_error,
        }


def verify_quantized(matrix, quantized: QuantizedMatrix, *,
                     min_elements: int = 1
                     ) -> QuantVerification:
    """Check a quantized matrix against its source, exactly.

    Scales and codes are recomputed from the source under
    the scheme, bit width, group size, and clip ratio the
    quantized form declares, and compared element by
    element. A scale copied from another block, a flipped
    code, an out of range code, or clipping that was
    applied without being declared each fail by name.
    """
    if not isinstance(quantized, QuantizedMatrix):
        raise ValueError(
            "quantized must be a QuantizedMatrix value")
    _check_int("min_elements", min_elements, positive=True)
    rows = _validate_matrix("matrix", matrix, allow_empty=True)
    tokens = len(rows)
    channels = len(rows[0]) if rows else 0
    checked = tokens * channels
    if checked < min_elements:
        return QuantVerification(
            verdict="unknown",
            violations=(
                f"only {checked} elements to check, below "
                f"the minimum {min_elements}; thin evidence "
                f"reads unknown, not pass",),
            checked_elements=checked,
            clipped_elements=0,
            bound_violations=0,
            max_abs_error=0.0)
    violations: list[str] = []
    if (quantized.tokens != tokens
            or quantized.channels != channels):
        violations.append(
            f"shape {quantized.tokens}x{quantized.channels} "
            f"does not match source {tokens}x{channels}")
        return QuantVerification(
            verdict="fail", violations=tuple(violations),
            checked_elements=checked, clipped_elements=0,
            bound_violations=0, max_abs_error=0.0)
    expected = _quantize_rows(
        rows, quantized.scheme, quantized.bits,
        quantized.group_size, quantized.clip_ratio)
    if len(quantized.scales) != len(expected.scales):
        violations.append(
            f"scale count {len(quantized.scales)} does not "
            f"match the {len(expected.scales)} groups the "
            f"scheme implies")
    else:
        wrong_scales = sum(
            1 for supplied, wanted in zip(
                quantized.scales, expected.scales)
            if supplied != wanted)
        if wrong_scales:
            violations.append(
                f"{wrong_scales} scales do not match the "
                f"scales recomputed from the source")
    qmax = _qmax(quantized.bits)
    out_of_range = 0
    wrong_codes = 0
    clipped = 0
    bound_violations = 0
    max_error = Fraction(0)
    for token in range(tokens):
        for channel in range(channels):
            code = quantized.codes[token][channel]
            if code < -qmax or code > qmax:
                out_of_range += 1
            if code != expected.codes[token][channel]:
                wrong_codes += 1
            value = rows[token][channel]
            index = _group_index(
                quantized.scheme, token, channel, channels,
                quantized.group_size)
            if index < len(quantized.scales):
                scale = quantized.scales[index]
            else:
                scale = Fraction(0)
            error = abs(value - code * scale)
            if error > max_error:
                max_error = error
            # Clipping is judged against the declared clip
            # ratio and the recomputed group peak: an
            # element past the clip bound is expected to be
            # clamped, and its error is accounted, not a
            # bound violation.
            peak = expected.scales[index] * qmax
            if quantized.clip_ratio:
                peak = peak / quantized.clip_ratio
            clip_bound = quantized.clip_ratio * peak
            if abs(value) > clip_bound:
                clipped += 1
            elif error > scale / 2:
                bound_violations += 1
    if out_of_range:
        violations.append(
            f"{out_of_range} codes outside the symmetric "
            f"range -{qmax} to {qmax}")
    if wrong_codes:
        violations.append(
            f"{wrong_codes} codes do not match the codes "
            f"recomputed from the source")
    if bound_violations:
        violations.append(
            f"{bound_violations} unclipped elements exceed "
            f"the scale over two error bound")
    return QuantVerification(
        verdict="fail" if violations else "pass",
        violations=tuple(violations),
        checked_elements=checked,
        clipped_elements=clipped,
        bound_violations=bound_violations,
        max_abs_error=float(max_error))


@dataclass(frozen=True)
class KVQuantRequest:
    """One block of keys and values, tokens by channels.

    Keys and values share a shape, as in one attention
    head. Elements may be ints, floats, or fractions;
    floats convert through their decimal spelling.
    """

    request_id: str
    keys: tuple
    values: tuple

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        keys = _validate_matrix("keys", self.keys)
        values = _validate_matrix("values", self.values)
        if (len(keys) != len(values)
                or len(keys[0]) != len(values[0])):
            raise ValueError(
                "keys and values must have the same shape")
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "values", values)

    @property
    def tokens(self) -> int:
        return len(self.keys)

    @property
    def channels(self) -> int:
        return len(self.keys[0])


@dataclass(frozen=True)
class PlannedQuantBlock:
    """How one block quantized under one policy."""

    request_id: str
    tokens: int
    channels: int
    mean_abs_error: float
    max_abs_error: float
    key_mean_abs_error: float
    value_mean_abs_error: float
    clipped_elements: int
    bound_violations: int
    scale_count: int
    total_bytes: int
    baseline_bytes: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "tokens": self.tokens,
            "channels": self.channels,
            "mean_abs_error": self.mean_abs_error,
            "max_abs_error": self.max_abs_error,
            "key_mean_abs_error": self.key_mean_abs_error,
            "value_mean_abs_error": self.value_mean_abs_error,
            "clipped_elements": self.clipped_elements,
            "bound_violations": self.bound_violations,
            "scale_count": self.scale_count,
            "total_bytes": self.total_bytes,
            "baseline_bytes": self.baseline_bytes,
        }


@dataclass(frozen=True)
class KVQuantPlan:
    policy: str
    bits: int
    requests: int
    elements: int
    mean_abs_error: float
    max_abs_error: float
    rmse: float
    key_mean_abs_error: float
    value_mean_abs_error: float
    key_max_abs_error: float
    value_max_abs_error: float
    clipped_elements: int
    clipped_fraction: float
    clipped_max_error: float
    bound_violations: int
    zero_elements: int
    zero_preserved: int
    scale_count: int
    code_bytes: int
    scale_bytes: int
    total_bytes: int
    baseline_bytes: int
    compression_ratio: float
    blocks: tuple[PlannedQuantBlock, ...] = ()

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "bits": self.bits,
            "requests": self.requests,
            "elements": self.elements,
            "mean_abs_error": self.mean_abs_error,
            "max_abs_error": self.max_abs_error,
            "rmse": self.rmse,
            "key_mean_abs_error": self.key_mean_abs_error,
            "value_mean_abs_error": self.value_mean_abs_error,
            "key_max_abs_error": self.key_max_abs_error,
            "value_max_abs_error": self.value_max_abs_error,
            "clipped_elements": self.clipped_elements,
            "clipped_fraction": self.clipped_fraction,
            "clipped_max_error": self.clipped_max_error,
            "bound_violations": self.bound_violations,
            "zero_elements": self.zero_elements,
            "zero_preserved": self.zero_preserved,
            "scale_count": self.scale_count,
            "code_bytes": self.code_bytes,
            "scale_bytes": self.scale_bytes,
            "total_bytes": self.total_bytes,
            "baseline_bytes": self.baseline_bytes,
            "compression_ratio": self.compression_ratio,
            "blocks": [b.to_dict() for b in self.blocks],
        }


@dataclass(frozen=True)
class KVQuantReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class KVQuantContract:
    """Caller bounds a quantization policy must meet."""

    max_mean_abs_error: float | None = None
    max_max_abs_error: float | None = None
    max_clipped_fraction: float | None = None
    max_bound_violations: int | None = None
    min_compression_ratio: float | None = None

    def __post_init__(self) -> None:
        bounds = (
            self.max_mean_abs_error,
            self.max_max_abs_error,
            self.max_clipped_fraction,
            self.max_bound_violations,
            self.min_compression_ratio,
        )
        if all(bound is None for bound in bounds):
            raise ValueError(
                "contract needs at least one bound; a gate "
                "that cannot fail is decoration")
        for name in ("max_mean_abs_error", "max_max_abs_error",
                     "min_compression_ratio"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value)
                if value < 0:
                    raise ValueError(
                        f"{name} must not be negative")
        if self.max_clipped_fraction is not None:
            _check_number("max_clipped_fraction",
                          self.max_clipped_fraction)
            if not 0 <= self.max_clipped_fraction <= 1:
                raise ValueError(
                    "max_clipped_fraction must be between "
                    "0 and 1")
        if self.max_bound_violations is not None:
            _check_int("max_bound_violations",
                       self.max_bound_violations)

    def check(self, plan: KVQuantPlan) -> KVQuantReport:
        violations = []
        if (self.max_mean_abs_error is not None
                and plan.mean_abs_error
                > self.max_mean_abs_error):
            violations.append(
                f"mean_abs_error {plan.mean_abs_error:.4f} "
                f"exceeds {self.max_mean_abs_error:.4f}")
        if (self.max_max_abs_error is not None
                and plan.max_abs_error
                > self.max_max_abs_error):
            violations.append(
                f"max_abs_error {plan.max_abs_error:.4f} "
                f"exceeds {self.max_max_abs_error:.4f}")
        if (self.max_clipped_fraction is not None
                and plan.clipped_fraction
                > self.max_clipped_fraction):
            violations.append(
                f"clipped_fraction "
                f"{plan.clipped_fraction:.4f} exceeds "
                f"{self.max_clipped_fraction:.4f}")
        if (self.max_bound_violations is not None
                and plan.bound_violations
                > self.max_bound_violations):
            violations.append(
                f"bound_violations {plan.bound_violations} "
                f"exceeds {self.max_bound_violations}")
        if (self.min_compression_ratio is not None
                and plan.compression_ratio
                < self.min_compression_ratio):
            violations.append(
                f"compression_ratio "
                f"{plan.compression_ratio:.3f} below "
                f"{self.min_compression_ratio:.3f}")
        return KVQuantReport(passed=not violations,
                             violations=tuple(violations))


@dataclass(frozen=True)
class KVQuantPolicyChoice:
    policy: str | None
    plans: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "plans": {k: v.to_dict()
                      for k, v in self.plans.items()},
            "reports": {k: v.to_dict()
                        for k, v in self.reports.items()},
        }


class KVQuantPlanner:
    """Replay KV blocks under each quantization policy.

    ``bits`` is the code width, ``group_size`` the channel
    group width for the per group policy, ``clip_ratio``
    the fraction of each group peak the grid covers (1
    means no clipping), and ``scale_bytes`` the stored
    size of one scale.
    """

    def __init__(self, *, bits: int = 8, group_size: int = 32,
                 clip_ratio=1, scale_bytes: int = 2) -> None:
        _check_bits(bits)
        _check_int("group_size", group_size, positive=True)
        _check_int("scale_bytes", scale_bytes, positive=True)
        self.bits = bits
        self.group_size = group_size
        self.clip_ratio = _check_clip_ratio(clip_ratio)
        self.scale_bytes = scale_bytes

    def plan(self, requests, *,
             policy: str = "k_channel_v_token") -> KVQuantPlan:
        if policy not in KV_QUANT_POLICIES:
            raise ValueError(
                f"policy must be one of {KV_QUANT_POLICIES}, "
                f"got {policy!r}")
        requests = self._validate(requests)
        key_scheme, value_scheme = _POLICY_SCHEMES[policy]
        totals = _Totals()
        blocks = []
        for request in requests:
            block = _Totals()
            for rows, scheme, is_key in (
                    (request.keys, key_scheme, True),
                    (request.values, value_scheme, False)):
                _quantized, measured = _quantize_and_measure(
                    rows, scheme, self.bits, self.group_size,
                    self.clip_ratio, is_key=is_key)
                block.merge(measured)
            totals.merge(block)
            blocks.append(PlannedQuantBlock(
                request_id=request.request_id,
                tokens=request.tokens,
                channels=request.channels,
                mean_abs_error=float(
                    block.error_sum / block.elements),
                max_abs_error=float(block.max_error),
                key_mean_abs_error=float(
                    block.key_error_sum / block.key_elements),
                value_mean_abs_error=float(
                    block.value_error_sum
                    / block.value_elements),
                clipped_elements=block.clipped,
                bound_violations=block.bound_violations,
                scale_count=block.scale_count,
                total_bytes=block.total_bytes(self),
                baseline_bytes=(
                    block.elements
                    * _BASELINE_BYTES_PER_ELEMENT),
            ))
        code_bytes = math.ceil(
            totals.elements * self.bits / 8)
        scale_bytes = totals.scale_count * self.scale_bytes
        total_bytes = code_bytes + scale_bytes
        baseline = totals.elements * _BASELINE_BYTES_PER_ELEMENT
        return KVQuantPlan(
            policy=policy,
            bits=self.bits,
            requests=len(requests),
            elements=totals.elements,
            mean_abs_error=float(
                totals.error_sum / totals.elements),
            max_abs_error=float(totals.max_error),
            rmse=math.sqrt(float(
                totals.squared_error_sum / totals.elements)),
            key_mean_abs_error=float(
                totals.key_error_sum / totals.key_elements),
            value_mean_abs_error=float(
                totals.value_error_sum / totals.value_elements),
            key_max_abs_error=float(totals.key_max_error),
            value_max_abs_error=float(totals.value_max_error),
            clipped_elements=totals.clipped,
            clipped_fraction=totals.clipped / totals.elements,
            clipped_max_error=float(totals.clipped_max_error),
            bound_violations=totals.bound_violations,
            zero_elements=totals.zero_elements,
            zero_preserved=totals.zero_preserved,
            scale_count=totals.scale_count,
            code_bytes=code_bytes,
            scale_bytes=scale_bytes,
            total_bytes=total_bytes,
            baseline_bytes=baseline,
            compression_ratio=baseline / total_bytes,
            blocks=tuple(blocks),
        )

    def choose_policy(self, requests,
                      policies=KV_QUANT_POLICIES, *,
                      contract: KVQuantContract | None = None
                      ) -> KVQuantPolicyChoice:
        policies = tuple(policies)
        if not policies:
            raise ValueError("choose_policy needs a candidate")
        if len(set(policies)) != len(policies):
            raise ValueError("candidate policies must be unique")
        plans = {p: self.plan(requests, policy=p)
                 for p in policies}
        reports = {}
        if contract is not None:
            reports = {p: contract.check(plans[p])
                       for p in policies}
            passing = [p for p in policies if reports[p].passed]
        else:
            passing = list(policies)
        chosen = None
        for policy in passing:
            if chosen is None:
                chosen = policy
                continue
            plan, best = plans[policy], plans[chosen]
            if (plan.mean_abs_error, plan.max_abs_error,
                    -plan.compression_ratio) < (
                        best.mean_abs_error, best.max_abs_error,
                        -best.compression_ratio):
                chosen = policy
        return KVQuantPolicyChoice(
            policy=chosen, plans=plans, reports=reports)

    @staticmethod
    def _validate(requests) -> list[KVQuantRequest]:
        try:
            requests = list(requests)
        except TypeError:
            raise ValueError(
                "requests must be a sequence of "
                "KVQuantRequest values") from None
        if not requests:
            raise ValueError("requests must not be empty")
        seen = set()
        for request in requests:
            if not isinstance(request, KVQuantRequest):
                raise ValueError(
                    "requests must be KVQuantRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"request id {request.request_id!r} "
                    f"listed twice")
            seen.add(request.request_id)
        return requests


class _Totals:
    """Exact running sums for one plan or one block."""

    def __init__(self) -> None:
        self.elements = 0
        self.error_sum = Fraction(0)
        self.squared_error_sum = Fraction(0)
        self.max_error = Fraction(0)
        self.key_elements = 0
        self.key_error_sum = Fraction(0)
        self.key_max_error = Fraction(0)
        self.value_elements = 0
        self.value_error_sum = Fraction(0)
        self.value_max_error = Fraction(0)
        self.clipped = 0
        self.clipped_max_error = Fraction(0)
        self.bound_violations = 0
        self.zero_elements = 0
        self.zero_preserved = 0
        self.scale_count = 0

    def merge(self, other: "_Totals") -> None:
        self.elements += other.elements
        self.error_sum += other.error_sum
        self.squared_error_sum += other.squared_error_sum
        self.max_error = max(self.max_error, other.max_error)
        self.key_elements += other.key_elements
        self.key_error_sum += other.key_error_sum
        self.key_max_error = max(
            self.key_max_error, other.key_max_error)
        self.value_elements += other.value_elements
        self.value_error_sum += other.value_error_sum
        self.value_max_error = max(
            self.value_max_error, other.value_max_error)
        self.clipped += other.clipped
        self.clipped_max_error = max(
            self.clipped_max_error, other.clipped_max_error)
        self.bound_violations += other.bound_violations
        self.zero_elements += other.zero_elements
        self.zero_preserved += other.zero_preserved
        self.scale_count += other.scale_count

    def total_bytes(self, planner: KVQuantPlanner) -> int:
        code_bytes = math.ceil(self.elements * planner.bits / 8)
        return code_bytes + self.scale_count * planner.scale_bytes
