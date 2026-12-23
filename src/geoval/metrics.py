"""Accuracy metrics under one combination of validation choices.

Fixed order of operations: weights, then bias removal, then outlier removal, then the metric.
"""
import numpy as np

BIAS = ("none", "global", "region", "block")
WEIGHT = ("pixel", "block")
OUTLIER = ("none", "fixed", "sd", "robust")


def pixel_weights(cache, weighting="pixel", class_share=None):
    """Weight of one pixel in each (block, class) cell.

    class_share gives target terrain shares. None keeps the shares as sampled.
    """
    n = cache.cum0[:, :, -1]
    if weighting == "pixel":
        w = np.ones_like(n)
    elif weighting == "block":
        w = np.repeat(1.0 / n.sum(1, keepdims=True), n.shape[1], axis=1)
    else:
        raise ValueError(weighting)
    if class_share is not None:
        share = np.asarray(class_share, float)
        have = (w * n).sum(0)
        if ((have == 0) & (share > 0)).any():
            raise ValueError("A target terrain class has no pixels in this sample.")
        w = w * np.divide(share / share.sum(), have, out=np.zeros_like(have), where=have > 0)
    return w


def bias_shift(cache, w, bias="none"):
    """Mean error removed from each block (m), before any outlier removal."""
    s0, s1 = (w * cache.cum0[:, :, -1]).sum(1), (w * cache.cum1[:, :, -1]).sum(1)
    if bias == "none":
        return np.zeros(len(s0))
    if bias == "global":
        return np.full(len(s0), s1.sum() / s0.sum())
    if bias == "region":
        _, g = np.unique(cache.group, return_inverse=True)
        return (np.bincount(g, s1) / np.bincount(g, s0))[g]
    if bias == "block":
        return np.divide(s1, s0, out=np.zeros_like(s1), where=s0 > 0)
    raise ValueError(bias)


def _weighted_quantile_half(values, weights):
    order = np.argsort(values, kind="stable")
    c = np.cumsum(weights[order])
    return values[order][np.searchsorted(c, 0.5 * c[-1])]


def center_and_nmad(cache, w, shift):
    """Pooled median and NMAD after the shift, to histogram resolution."""
    n_bin = len(cache.centers)
    k = np.rint(shift / cache.width).astype(int)
    pooled = np.zeros(n_bin)
    per_block = np.einsum("bk,bkj->bj", w, cache.counts)
    for step in np.unique(k):
        h = per_block[k == step].sum(0)
        src = np.arange(n_bin)
        np.add.at(pooled, np.clip(src - step, 0, n_bin - 1), h)
    med = _weighted_quantile_half(cache.centers, pooled)
    return med, 1.4826 * _weighted_quantile_half(np.abs(cache.centers - med), pooled)


def evaluate(cache, bias="none", weighting="pixel", outlier="none", class_share=None, fixed_limit=50.0, sd_k=3.0, robust_k=3.0):
    """Return ME, RMSE, NMAD and the share of weight kept after outlier removal."""
    w = pixel_weights(cache, weighting, class_share)
    shift = bias_shift(cache, w, bias)
    med, nmad = center_and_nmad(cache, w, shift)
    if outlier == "none":
        lo, hi = np.full(len(shift), -np.inf), np.full(len(shift), np.inf)
    elif outlier == "fixed":
        lo, hi = shift - fixed_limit, shift + fixed_limit
    elif outlier == "sd":
        n0, n1, n2 = ((w * c[:, :, -1]).sum(1) for c in (cache.cum0, cache.cum1, cache.cum2))
        mean = (n1 - shift * n0).sum() / n0.sum()
        sd = np.sqrt((n2 - 2 * shift * n1 + shift**2 * n0).sum() / n0.sum() - mean**2)
        lo, hi = shift + mean - sd_k * sd, shift + mean + sd_k * sd
    elif outlier == "robust":
        lo, hi = shift + med - robust_k * nmad, shift + med + robust_k * nmad
    else:
        raise ValueError(outlier)
    i, j = np.searchsorted(cache.centers, lo, "left"), np.searchsorted(cache.centers, hi, "right")
    b = np.arange(len(shift))
    m0, m1, m2 = ((c[b, :, j] - c[b, :, i]) * w for c in (cache.cum0, cache.cum1, cache.cum2))
    kept = m0.sum()
    if kept <= 0:
        raise ValueError("Outlier removal kept no pixels.")
    s = shift[:, None]
    me = (m1 - s * m0).sum() / kept
    mse = (m2 - 2 * s * m1 + s**2 * m0).sum() / kept
    return {"me": me, "rmse": float(np.sqrt(max(mse, 0.0))), "nmad": nmad,
            "kept": kept / (w * cache.cum0[:, :, -1]).sum()}
