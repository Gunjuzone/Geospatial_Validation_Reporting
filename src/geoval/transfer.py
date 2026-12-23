"""Transfer range: where the mean error of a new block in a new region should fall.

Model: block mean error = overall mean + region effect + block effect. Variances come from one-way random-effects analysis
of variance, allowing unequal block counts. This is a standard prediction interval, applied here to elevation error.
"""
import numpy as np
from scipy import stats


def transfer_range(block_me, region, level=0.95):
    """Center and half-width (m), with the between-region and within-region standard deviations."""
    y = np.asarray(block_me, float)
    _, g = np.unique(region, return_inverse=True)
    n = np.bincount(g)
    k, total = len(n), len(y)
    if k < 3 or total <= k:
        raise ValueError("Need at least three regions and more blocks than regions.")
    means = np.bincount(g, y) / n
    within = ((y - means[g]) ** 2).sum() / (total - k)
    between_ms = (n * (means - y.mean()) ** 2).sum() / (k - 1)
    between = max(0.0, (between_ms - within) / ((total - (n**2).sum() / total) / (k - 1)))
    center_var = (between + within / n).sum() / k**2
    half = stats.t.ppf(0.5 + level / 2, k - 1) * np.sqrt(between + within + center_var)
    return {"center": means.mean(), "half_width": half, "sd_region": between**0.5, "sd_block": within**0.5, "regions": k}
