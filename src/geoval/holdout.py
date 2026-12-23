"""Part B: do published accuracy figures give honest error ranges at held-out blocks?"""
import numpy as np
from scipy import stats

from .metrics import evaluate


def interval_table(cache, level=0.95):
    """Leave out one region at a time and test three ranges for the mean error of each held-out block.

    naive: training ME +/- z * RMSE / sqrt(number of pixels)
    rmse:  0 +/- RMSE, a common informal reading
    block: training mean of block ME +/- t * s * sqrt(1 + 1 / number of blocks)
    """
    me = cache.block_mean()
    z = stats.norm.ppf(0.5 + level / 2)
    rows = []
    for region in np.unique(cache.group):
        out = cache.group == region
        train = cache.take(np.flatnonzero(~out))
        n_block = int((~out).sum())
        if n_block < 3:
            raise ValueError("Too few training blocks.")
        fit = evaluate(train)
        n_pixel = train.cum0[:, :, -1].sum()
        half = {"naive": (fit["me"], z * fit["rmse"] / np.sqrt(n_pixel)), "rmse": (0.0, fit["rmse"]),
                "block": (me[~out].mean(), stats.t.ppf(0.5 + level / 2, n_block - 1) * me[~out].std(ddof=1)
                          * np.sqrt(1 + 1 / n_block))}
        for name, (mid, h) in half.items():
            rows.append({"region": region, "range": name, "center": mid, "half_width": h, "n_heldout": int(out.sum()),
                         "covered": float((np.abs(me[out] - mid) <= h).mean())})
    return rows


def coverage(rows):
    """Coverage per range, averaged over held-out blocks and over regions."""
    result = {}
    for name in dict.fromkeys(r["range"] for r in rows):
        s = [r for r in rows if r["range"] == name]
        c, n = np.array([r["covered"] for r in s]), np.array([r["n_heldout"] for r in s])
        result[name] = {"by_block": float((c * n).sum() / n.sum()), "by_region": float(c.mean()),
                        "worst_region": float(c.min()), "mean_half_width": float(np.mean([r["half_width"] for r in s]))}
    return result
