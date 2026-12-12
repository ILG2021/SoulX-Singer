"""Silence-aware vocal slicing on the SVC 50 Hz pitch grid."""
import numpy as np


def vocal_ranges(samples, sr, hop):
    """Yield half-open sample ranges. Split long phrases without losing the tail."""
    minimum, maximum = 2 * sr, 16 * sr
    length = len(samples)
    if length < minimum:
        return
    if length <= maximum:
        yield 0, length
        return

    padded = np.pad(samples, (0, -length % hop))
    power = np.mean(padded.reshape(-1, hop) ** 2, axis=1)
    active = np.flatnonzero(power >= 10 ** (-42 / 10))
    if not active.size:
        return

    # Break at 400 ms pauses, retaining up to 240 ms on each side.
    gaps = np.flatnonzero(np.diff(active) > 20)
    start = max(0, active[0] - 12) * hop
    for gap in gaps:
        left, right = active[gap] + 1, active[gap + 1]
        middle = (left + right) // 2
        end = min(left + 12, middle) * hop
        if end - start < minimum or (active[-1] + 1 - right) * hop < minimum:
            continue
        yield from split_long(start, end, power, minimum, maximum, hop)
        start = max(right - 12, middle) * hop
    end = min(length, (active[-1] + 13) * hop)
    yield from split_long(start, end, power, minimum, maximum, hop)


def split_long(start, end, power, minimum, maximum, hop):
    while end - start > maximum:
        # Prefer a quiet frame near the limit, reserving a full final clip.
        first = (start + maximum * 3 // 4) // hop
        last = min(start + maximum, end - minimum) // hop
        cut = (last - np.argmin(power[first:last + 1][::-1])) * hop
        yield start, cut
        start = cut
    if end - start >= minimum:
        yield start, end
