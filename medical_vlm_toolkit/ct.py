"""Window CT intensities and blend overlapping depth-first feature maps."""

from dataclasses import dataclass

import numpy as np


def window_hu(volume, bounds, *, uint8=False):
    """Map HU intervals to [0, 1] or [0, 255], appending a channel dimension."""
    x = np.asarray(volume, dtype=np.float32)
    limits = np.asarray(bounds, dtype=np.float32)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite HU values")
    if limits.ndim != 2 or limits.shape[1] != 2 or not len(limits):
        raise ValueError("Supply a list of (lower, upper) intervals")
    if not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Each window needs finite, increasing bounds")
    low, high = limits.T
    result = np.clip((x[..., None] - low) / (high - low), 0, 1)
    return np.rint(result * 255).astype(np.uint8) if uint8 else result


def _ceil_div(n, step):
    return (n + step - 1) // step


@dataclass(frozen=True)
class SlabPlan:
    """Overlap depth-first slabs. Alignment is in input slices, not millimeters."""

    depth: int
    size: int = 128
    overlap: int = 32
    alignment: int = 16

    def __post_init__(self):
        args = (self.depth, self.size, self.overlap, self.alignment)
        if any(type(v) is not int for v in args):
            raise TypeError("Plan dimensions must be integers")
        if min(self.depth, self.size, self.alignment) < 1:
            raise ValueError("Depth, size and alignment must be positive")
        if not 0 <= self.overlap < self.size:
            raise ValueError("Overlap must be in [0, size)")
        if self.size % self.alignment or (self.size - self.overlap) % self.alignment:
            raise ValueError("Size and step must be multiples of alignment")

    @property
    def padded_depth(self):
        return max(self.size, _ceil_div(self.depth, self.alignment) * self.alignment)

    @property
    def starts(self):
        """Spread aligned starts evenly with at least the requested overlap."""
        span = (self.padded_depth - self.size) // self.alignment
        if not span:
            return (0,)
        steps = _ceil_div(span, (self.size - self.overlap) // self.alignment)
        return tuple(round(i * span / steps) * self.alignment for i in range(steps + 1))

    def split(self, volume):
        """Yield views of [D, ...]; repeat the last slice for trailing padding."""
        x = np.asarray(volume)
        if not x.ndim or x.shape[0] != self.depth:
            raise ValueError("The first axis must match the planned depth")
        for start in self.starts:
            block = x[start:start + self.size]
            extra = self.size - len(block)
            if extra:
                block = np.pad(block, [(0, extra)] + [(0, 0)] * (x.ndim - 1), mode="edge")
            yield block

    def stitch(self, blocks, *, stride=1):
        """Blend [size/stride, ...] features; discard fully padded depth cells."""
        if type(stride) is not int or stride < 1 or self.alignment % stride:
            raise ValueError("Feature stride must be a positive divisor of alignment")
        length = self.size // stride
        pos = np.arange(length, dtype=np.float32)
        weight = np.minimum(pos + 1, length - pos)
        norm = np.zeros(self.padded_depth // stride, dtype=np.float32)
        result = None
        for start, values in zip(self.starts, blocks, strict=True):
            b = np.asarray(values, dtype=np.float32)
            if not b.ndim or b.shape[0] != length or not np.isfinite(b).all():
                raise ValueError("Expected finite features at the planned stride")
            if result is None:
                result = np.zeros((len(norm), *b.shape[1:]), dtype=np.float32)
                broadcast = (length,) + (1,) * (b.ndim - 1)
            if b.shape[1:] != result.shape[1:]:
                raise ValueError("Inconsistent feature shapes")
            region = slice(start // stride, start // stride + length)
            result[region] += b * weight.reshape(broadcast)
            norm[region] += weight
        if np.any(norm <= 0):
            raise ValueError("Uncovered depth cells")
        result /= norm.reshape((len(norm),) + (1,) * (result.ndim - 1))
        return result[:_ceil_div(self.depth, stride)]
