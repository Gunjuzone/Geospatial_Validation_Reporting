"""Spatial-correlation range for the mean error of a block, in the manner of Hugonnet et al. 2022 (not their code).

A variogram is fitted to error differences within and between sites, leaving out every pair that touches the hidden region.
The fitted model gives the variance of a block mean and of the training mean.
Not included: scaling of errors by slope and curvature.
"""
import numpy as np
from scipy.optimize import nnls


def spherical(h, r):
    u = np.minimum(np.asarray(h, float) / r, 1.0)
    return 1.5 * u - 0.5 * u**3


class PairSample:
    """Random pairs of valid cells by distance. errors and ok: (site, row, column), row 0 in the north; x, y: south-west corners."""

    def __init__(self, errors, ok, x, y, region, cell=30, per_bin=20000, n_within=14, n_between=8, seed=42):
        self.e, self.ok, self.region, self.cell = errors, ok, np.asarray(region), cell
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.sites = np.flatnonzero(ok.reshape(len(ok), -1).any(1))
        self.n = errors.shape[1]
        rng = np.random.default_rng(seed)
        side = self.n * cell
        far = np.hypot(self.x[self.sites, None] - self.x[self.sites], self.y[self.sites, None] - self.y[self.sites]).max() / 2
        bins = []
        edges = np.geomspace(cell, side, n_within + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            bins.append(self._collect(rng, per_bin, lambda m: self._within(rng, m, lo, hi)))
        if far > 1.2 * side:
            edges = np.geomspace(side, far, n_between + 1)
            for lo, hi in zip(edges[:-1], edges[1:]):
                bins.append(self._collect(rng, per_bin, lambda m: self._between(rng, m, lo, hi)))
        self.bins = [b for b in bins if b is not None]
        # Pairs of any two training cells, for the variance of the training mean.
        self.any = self._collect(rng, 10 * per_bin, lambda m: self._between(rng, m, 0, np.inf))

    def _finish(self, s, i, j, t, k, l, lo, hi):
        inside = (k >= 0) & (k < self.n) & (l >= 0) & (l < self.n)
        s, i, j, t, k, l = (v[inside] for v in (s, i, j, t, k, l))
        h = np.hypot(self.x[t] - self.x[s] + (l - j) * self.cell, self.y[t] - self.y[s] - (k - i) * self.cell)
        keep = self.ok[s, i, j] & self.ok[t, k, l] & (h >= lo) & (h < hi)
        s, i, j, t, k, l, h = (v[keep] for v in (s, i, j, t, k, l, h))
        return np.array([h, self.e[s, i, j].astype(float) - self.e[t, k, l], s, t])

    def _within(self, rng, m, lo, hi):
        s, (i, j) = rng.choice(self.sites, m), rng.integers(0, self.n, (2, m))
        h, a = np.exp(rng.uniform(np.log(lo), np.log(hi), m)), rng.uniform(0, 2 * np.pi, m)
        k, l = (i + np.rint(h * np.sin(a) / self.cell)).astype(int), (j + np.rint(h * np.cos(a) / self.cell)).astype(int)
        return self._finish(s, i, j, s, k, l, lo, hi)

    def _between(self, rng, m, lo, hi):
        s, t = rng.choice(self.sites, m), rng.choice(self.sites, m)
        i, j, k, l = rng.integers(0, self.n, (4, m))
        return self._finish(s, i, j, t, k, l, lo, hi)

    @staticmethod
    def _collect(rng, want, draw, rounds=200):
        got, n = [], 0
        for _ in range(rounds):
            got.append(draw(4 * want))
            n += got[-1].shape[1]
            if n >= want:
                break
        return np.concatenate(got, 1)[:, :want] if n >= 100 else None

    def fit(self, hidden=None, robust=True):
        """Sills of the nested models, from pairs that do not touch the hidden region."""
        lag, gamma = [], []
        for b in self.bins:
            b = b[:, self._allowed(b, hidden)]
            if b.shape[1] < 100:
                continue
            lag.append(b[0].mean())
            gamma.append(2.198 * np.median(np.abs(b[1])) ** 2 / 2 if robust else (b[1] ** 2).mean() / 2)
        lag, gamma = np.array(lag), np.maximum(gamma, 1e-9)
        ranges = np.geomspace(1.5 * self.cell, lag.max(), 25)
        design = np.column_stack([np.ones_like(lag)] + [spherical(lag, r) for r in ranges])
        sills, _ = nnls(design / gamma[:, None], np.ones_like(gamma))
        return {"nugget": sills[0], "sills": sills[1:], "ranges": ranges, "lag": lag, "gamma": gamma}

    def _allowed(self, b, hidden):
        if hidden is None:
            return np.ones(b.shape[1], bool)
        out = self.region == hidden
        return ~(out[b[2].astype(int)] | out[b[3].astype(int)])

    def sd(self, size, hidden=None, robust=True):
        """SD of the difference between a new block mean and the training mean, with its parts. size in m."""
        f = self.fit(hidden, robust)
        n = int(size // self.cell)
        d = np.abs(np.arange(-n + 1, n))
        w = ((n - d)[:, None] * (n - d)[None, :]) / n**4
        h = np.hypot(d[:, None], d[None, :]) * self.cell
        block = f["nugget"] / n**2 + sum(s * (w * (1 - spherical(h, r))).sum() for s, r in zip(f["sills"], f["ranges"]) if s > 0)
        apart = self.any[0, self._allowed(self.any, hidden)]
        center = sum(s * (1 - spherical(apart, r)).mean() for s, r in zip(f["sills"], f["ranges"]) if s > 0)
        return {"sd": float(np.sqrt(block + center)), "sd_block": float(np.sqrt(block)), "sd_center": float(np.sqrt(center))}
