"""Cache of signed errors as fine histograms per block and terrain class.

Errors are product minus reference, in meters. Histograms keep enough detail for trimming, medians and reweighting,
which per-block means and variances cannot support.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class ErrorCache:
    counts: np.ndarray  # (block, class, bin) pixel counts
    centers: np.ndarray  # (bin,) error value of each bin, m
    group: np.ndarray  # (block,) region label used for bias removal and hold-out
    n_clipped: int = 0  # pixels outside the histogram range, moved to the end bins

    def __post_init__(self):
        c, x = self.counts, self.centers
        zero = np.zeros(c.shape[:2] + (1,))
        # Cumulative moments let a trimmed sum be read from two bin positions.
        self.cum0 = np.concatenate([zero, np.cumsum(c, axis=2, dtype=float)], axis=2)
        self.cum1 = np.concatenate([zero, np.cumsum(c * x, axis=2)], axis=2)
        self.cum2 = np.concatenate([zero, np.cumsum(c * x**2, axis=2)], axis=2)
        self.width = float(x[1] - x[0])

    def take(self, idx):
        """Cache for a sample of blocks. Blocks may repeat."""
        idx = np.asarray(idx)
        return ErrorCache(self.counts[idx], self.centers, self.group[idx], self.n_clipped)

    def block_mean(self):
        """Mean error of each block over all its pixels (m)."""
        return self.cum1[:, :, -1].sum(1) / self.cum0[:, :, -1].sum(1)


def build_cache(error, block, terrain, group_of_block, n_class, limit=150.0, width=0.05):
    """Build a cache from flat arrays of pixel error, block index and terrain class."""
    error, block, terrain = np.asarray(error, float), np.asarray(block), np.asarray(terrain)
    ok = np.isfinite(error)
    error, block, terrain = error[ok], block[ok], terrain[ok]
    n_bin = int(round(2 * limit / width))
    centers = -limit + width * (np.arange(n_bin) + 0.5)
    raw = np.floor((error + limit) / width).astype(int)
    clipped = int(((raw < 0) | (raw >= n_bin)).sum())
    b = np.clip(raw, 0, n_bin - 1)
    n_block = len(group_of_block)
    flat = np.ravel_multi_index((block, terrain, b), (n_block, n_class, n_bin))
    counts = np.bincount(flat, minlength=n_block * n_class * n_bin).reshape(n_block, n_class, n_bin)
    if (counts.sum((1, 2)) == 0).any():
        raise ValueError("Some blocks have no valid pixels. Remove them first.")
    return ErrorCache(counts, centers, np.asarray(group_of_block), clipped)
