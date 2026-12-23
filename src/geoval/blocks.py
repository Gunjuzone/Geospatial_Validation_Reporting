"""Block means, the ranges compared in the paper, and their tests on blocks from regions not used to derive them.

Errors are product minus reference, in meters.
"""
from dataclasses import dataclass

import numpy as np
from scipy import stats

from geoval.transfer import transfer_range

SEED = 42
SIMPLE = ("pixel", "rmse", "plain block", "transfer")


@dataclass
class Blocks:
    n: np.ndarray  # valid cells
    s1: np.ndarray  # sum of errors
    s2: np.ndarray  # sum of squared errors
    slope: np.ndarray  # mean slope of valid cells, degrees
    region: np.ndarray  # integer code

    def __post_init__(self):
        self.mean = self.s1 / self.n

    def take(self, use):
        return Blocks(self.n[use], self.s1[use], self.s2[use], self.slope[use], self.region[use])


def cut(errors, ok, slope, region, k, min_share):
    """Cut (site, row, column) arrays into blocks of k by k cells. Keeps blocks with enough valid cells."""
    m, side = errors.shape[0], errors.shape[1]
    if side % k:
        raise ValueError("Block size must divide the site.")

    def total(a):
        return a.reshape(m, side // k, k, side // k, k).sum((2, 4)).ravel()
    e = np.where(ok, errors, 0.0).astype(float)
    n = total(ok.astype(float))
    use = (n > 0) & (n >= min_share * k * k)
    owner = np.repeat(np.asarray(region), (side // k) ** 2)
    n = np.where(use, n, 1)
    return Blocks(n[use], total(e)[use], total(e**2)[use], (total(np.where(ok, slope, 0.0)) / n)[use], owner[use])


def derive(b, n=None):
    """Center and half-width of each simple range from the blocks given.

    n: valid cells of the blocks to be predicted. It matters only for the pixel range, which treats all cells as independent.
    Without n, the median block is used.
    """
    n = np.median(b.n) if n is None else n
    cells, m, y = b.n.sum(), len(b.n), b.mean
    me, rmse = b.s1.sum() / cells, np.sqrt(b.s2.sum() / cells)
    t = transfer_range(y, b.region)
    return {"pixel": (me, 1.96 * rmse * np.sqrt(1 / cells + 1 / n)), "rmse": (0.0, rmse),
            "plain block": (y.mean(), stats.t.ppf(0.975, m - 1) * y.std(ddof=1) * np.sqrt(1 + 1 / m)),
            "transfer": (t["center"], t["half_width"])}


def interval_score(y, mid, half, alpha=0.05):
    return 2 * half + 2 / alpha * np.maximum(np.abs(y - mid) - half, 0)


def summarize(b, mid, half, use=None, draws=2000):
    """Coverage with an interval from resampling regions, width and score. mid and half hold one value per block."""
    use = np.ones(len(b.n), bool) if use is None else use
    y, mid, half = b.mean[use], np.broadcast_to(mid, b.mean.shape)[use], np.broadcast_to(half, b.mean.shape)[use]
    _, g = np.unique(b.region[use], return_inverse=True)
    n = np.bincount(g)
    hit = np.bincount(g, np.abs(y - mid) <= half)
    pick = np.random.default_rng(SEED).integers(0, len(n), (draws, len(n)))
    boot = hit[pick].sum(1) / n[pick].sum(1)
    return {"coverage": hit.sum() / n.sum(), "coverage_95": np.percentile(boot, [2.5, 97.5]).tolist(), "worst_region": (hit / n).min(),
            "half_width": half.mean(), "interval_score": interval_score(y, mid, half).mean(), "blocks": int(n.sum()), "regions": len(n)}


def held_out(b, size, pairs=None):
    """Hide each region in turn, derive every range from the others, and test it on the hidden blocks."""
    names = SIMPLE + (("spatial", "spatial, ordinary") if pairs is not None else ())
    mid, half = ({k: np.empty(len(b.n)) for k in names} for _ in range(2))
    for r in np.unique(b.region):
        out = b.region == r
        found = derive(b.take(~out), b.n[out])
        if pairs is not None:
            for name, robust in (("spatial", True), ("spatial, ordinary", False)):
                found[name] = (found["pixel"][0], 1.96 * pairs.sd(size, r, robust)["sd"])
        for name, (c, h) in found.items():
            mid[name][out], half[name][out] = c, h
    lo, hi = np.quantile(b.slope, [1 / 3, 2 / 3])
    parts = {"all": None, "flattest third": b.slope <= lo, "steepest third": b.slope >= hi}
    result = {part: {k: summarize(b, mid[k], half[k], use) for k in names} for part, use in parts.items()}
    result["mean slope of thirds"] = [float(b.slope[parts[p]].mean()) for p in ("flattest third", "steepest third")]
    return result


def few_regions(b, sizes=(3, 4, 5, 6, 8, 12, 16), n_draw=500):
    """Ranges from a few random regions, tested on all blocks of the regions left out. Mean coverage, half-width, score."""
    rng, regions, result = np.random.default_rng(SEED), np.unique(b.region), {}
    names = ("rmse", "plain block", "transfer")
    for k in sizes:
        if k > len(regions) - 2:
            continue
        rows = np.empty((n_draw, len(names), 3))
        for d in range(n_draw):
            use = np.isin(b.region, rng.choice(regions, k, replace=False))
            found, y = derive(b.take(use)), b.mean[~use]
            for q, name in enumerate(names):
                c, h = found[name]
                rows[d, q] = (np.abs(y - c) <= h).mean(), h, interval_score(y, c, h).mean()
        result[k] = {name: dict(zip(("coverage", "half_width", "interval_score"), rows[:, q].mean(0).tolist())) for q, name in enumerate(names)}
    return {"curve": result, "transfer catches": {o: crossing(result, o) for o in ("plain block", "rmse")}}


def crossing(curve, other):
    """Fewest regions from which the transfer range scores no worse than the other, there and at every larger number."""
    found = "not reached"
    for k in sorted(curve, reverse=True):
        if curve[k]["transfer"]["interval_score"] > curve[k][other]["interval_score"]:
            break
        found = k
    return found


def join(tables):
    """Pool blocks of several countries, keeping their regions apart."""
    code, region = 0, []
    for t in tables:
        _, g = np.unique(t.region, return_inverse=True)
        region.append(g + code)
        code += g.max() + 1
    return Blocks(*(np.concatenate([getattr(t, k) for t in tables]) for k in ("n", "s1", "s2", "slope")), np.concatenate(region))


def across(tables, spatial_half=None):
    """Derive from one country or two, test on another. tables: country -> Blocks. spatial_half: country -> {name: half-width}."""
    result = {}
    for target, test in tables.items():
        others = [c for c in tables if c != target]
        for source in [[c] for c in others] + ([others] if len(others) > 1 else []):
            b = tables[source[0]] if len(source) == 1 else join([tables[c] for c in source])
            found = derive(b, test.n)
            if spatial_half and len(source) == 1:
                found |= {k: (found["pixel"][0], h) for k, h in spatial_half[source[0]].items()}
            result[" + ".join(source) + " -> " + target] = {k: {"center": c, **summarize(test, c, h)} for k, (c, h) in found.items()}
    return result
