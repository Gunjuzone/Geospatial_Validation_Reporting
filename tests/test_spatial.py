import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from geoval.spatial import PairSample

N, CELL, SIZE = 64, 30, 480


def world(seed, sd_region=0.5, sd_site=0.4, regions=40, per_region=4):
    """Region effect + site effect + smooth field + cell noise, on scattered sites."""
    rng = np.random.default_rng(seed)
    n = regions * per_region
    region = np.repeat(np.arange(regions), per_region)
    gx, gy = region % 8, region // 8
    x = gx * 100000 + rng.integers(0, 20, n) * 2000.0
    y = gy * 100000 + rng.integers(0, 20, n) * 2000.0
    smooth = np.array([gaussian_filter(rng.normal(size=(N, N)), 4, mode="wrap") for _ in range(n)])
    e = 0.3 + (rng.normal(0, sd_region, regions)[region] + rng.normal(0, sd_site, n))[:, None, None]
    e = e + 0.5 * smooth / smooth.std() + rng.normal(0, 0.8, (n, N, N))
    return e, x, y, region


def block_means(e):
    k = SIZE // CELL
    return e.reshape(len(e), N // k, k, N // k, k).mean((2, 4)).reshape(len(e), -1)


@pytest.mark.parametrize("robust", [True, False])
def test_recovers_spread_of_block_means_including_differences_between_sites(robust):
    got, truth = [], []
    for seed in range(6):
        e, x, y, region = world(seed)
        got.append(PairSample(e, np.ones(e.shape, bool), x, y, region, CELL, per_bin=5000).sd(SIZE, robust=robust)["sd_block"])
        truth.append(np.mean((block_means(e) - 0.3) ** 2))
    assert np.mean(got) == pytest.approx(np.sqrt(np.mean(truth)), rel=0.10)


def test_ignores_the_hidden_region():
    e, x, y, region = world(1)
    ok = np.ones(e.shape, bool)
    a = PairSample(e, ok, x, y, region, CELL, per_bin=5000)
    wild = e.copy()
    wild[region == 3] = wild[region == 3] * 50 + 100
    b = PairSample(wild, ok, x, y, region, CELL, per_bin=5000)
    for robust in (True, False):
        assert a.sd(SIZE, 3, robust) == b.sd(SIZE, 3, robust)
    assert b.sd(SIZE, None, False)["sd"] > 2 * a.sd(SIZE, None, False)["sd"]


def test_skips_invalid_cells():
    e, x, y, region = world(2)
    ok = np.random.default_rng(0).random(e.shape) > 0.4
    clean = PairSample(e, ok, x, y, region, CELL, per_bin=3000).sd(SIZE)
    assert PairSample(np.where(ok, e, np.nan), ok, x, y, region, CELL, per_bin=3000).sd(SIZE) == clean


def test_range_covers_hidden_regions():
    hit = []
    for seed in range(10, 14):
        e, x, y, region = world(seed, regions=24)
        p, m = PairSample(e, np.ones(e.shape, bool), x, y, region, CELL, per_bin=3000), block_means(e)
        for r in range(24):
            out = region == r
            hit.append(np.abs(m[out] - e[~out].mean()) <= 1.96 * p.sd(SIZE, r)["sd"])
    assert 0.89 <= np.mean(hit) <= 0.98
