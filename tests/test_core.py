"""Checks against direct calculation on raw errors and against cases with known answers."""
import numpy as np
import pytest

from geoval.errorcache import build_cache
from geoval.experiment import decompose, run_grid, sign_change
from geoval.holdout import coverage, interval_table
from geoval.metrics import evaluate
from geoval.sobol import sobol_full_grid


def simulate(seed=0, n_block=24, n_region=4, region_sd=1.0, block_sd=1.0, pixels=1500):
    rng = np.random.default_rng(seed)
    group = np.arange(n_block) % n_region
    offset = rng.normal(0, region_sd, n_region)[group] + rng.normal(0, block_sd, n_block)
    n = rng.integers(pixels // 2, pixels, n_block)
    block = np.repeat(np.arange(n_block), n)
    terrain = rng.integers(0, 3, block.size)
    error = offset[block] + rng.standard_t(4, block.size) * (1 + terrain)
    return error, block, terrain, group


def direct(error, block, terrain, group, bias, weighting, outlier, share, limit=8.0, k=3.0):
    w = np.ones(error.size)
    if weighting == "block":
        w = 1 / np.bincount(block)[block]
    if share is not None:
        w = w * (np.array(share) / np.bincount(terrain, w))[terrain]
    lab = {"none": None, "global": np.zeros_like(block), "region": group[block], "block": block}[bias]
    e = error if lab is None else error - (np.bincount(lab, w * error) / np.bincount(lab, w))[lab]

    def med(v):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return v[o][np.searchsorted(c, c[-1] / 2)]
    m = med(e)
    nmad = 1.4826 * med(np.abs(e - m))
    mean = np.average(e, weights=w)
    sd = np.sqrt(np.average((e - mean) ** 2, weights=w))
    keep = {"none": np.ones(e.size, bool), "fixed": np.abs(e) <= limit, "sd": np.abs(e - mean) <= k * sd,
            "robust": np.abs(e - m) <= k * nmad}[outlier]
    return np.sqrt(np.average(e[keep] ** 2, weights=w[keep])), nmad


@pytest.mark.parametrize("bias", ["none", "global", "region", "block"])
@pytest.mark.parametrize("weighting", ["pixel", "block"])
@pytest.mark.parametrize("outlier", ["none", "fixed", "sd", "robust"])
@pytest.mark.parametrize("share", [None, [0.7, 0.2, 0.1]])
def test_matches_direct_calculation(bias, weighting, outlier, share):
    raw = simulate()
    got = evaluate(build_cache(*raw, 3), bias, weighting, outlier, share, fixed_limit=8.0)
    rmse, nmad = direct(*raw, bias, weighting, outlier, share)
    assert got["rmse"] == pytest.approx(rmse, abs=0.03)
    assert got["nmad"] == pytest.approx(nmad, abs=0.12)


def test_removing_block_bias_cannot_raise_untrimmed_rmse():
    c = build_cache(*simulate(), 3)
    r = [evaluate(c, b)["rmse"] for b in ("none", "global", "region", "block")]
    assert r == sorted(r, reverse=True)


def test_sobol_known_answer():
    a, b = np.array([-1.0, 1.0]), np.array([-1.0, 1.0])
    s = sobol_full_grid(2 * a[:, None] + b[None, :] + a[:, None] * b[None, :], ["a", "b"])
    assert s["variance"] == pytest.approx(6)
    assert s["first"]["a"] == pytest.approx(4 / 6)
    assert s["terms"]["a:b"] == pytest.approx(1 / 6)
    assert s["total"]["b"] == pytest.approx(2 / 6)


def test_sobol_shares_sum_to_one_with_unequal_weights():
    y = np.random.default_rng(1).normal(size=(3, 2, 4))
    s = sobol_full_grid(y, list("abc"), [[1, 2, 3], [1, 4], [1, 1, 1, 5]])
    assert sum(s["terms"].values()) == pytest.approx(1)


def test_inert_factor_gets_no_share():
    y = np.random.default_rng(2).normal(size=(3, 1, 4)) * np.ones((1, 5, 1))
    assert sobol_full_grid(y, list("abc"))["total"]["b"] == pytest.approx(0, abs=1e-12)


def test_block_range_covers_when_blocks_are_exchangeable():
    hits = [coverage(interval_table(build_cache(*simulate(s, 40, 5, region_sd=0.0, pixels=200), 3)))["block"]["by_block"]
            for s in range(60)]
    assert np.mean(hits) == pytest.approx(0.95, abs=0.02)


def test_naive_range_fails_and_region_offsets_hurt_coverage():
    near, far = [], []
    for s in range(40):
        near.append(coverage(interval_table(build_cache(*simulate(s, 40, 5, 0.0, pixels=200), 3))))
        far.append(coverage(interval_table(build_cache(*simulate(s, 40, 5, 3.0, 0.5, pixels=200), 3))))
    assert np.mean([c["naive"]["by_block"] for c in near]) < 0.3
    assert np.mean([c["block"]["worst_region"] for c in far]) < np.mean([c["block"]["worst_region"] for c in near])


def test_grid_is_reproducible_and_decomposes():
    a, b, t, g = simulate(3)
    caches = {"p1": build_cache(a, b, t, g, 3), "p2": build_cache(a * 1.1 - 0.5, b, t, g, 3)}
    f = {"bias": ["none", "block"], "weighting": ["pixel", "block"], "outlier": ["none", "robust"],
         "class_share": [None, [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]}
    y = run_grid(caches, f, 4, 3, seed=7)
    assert np.array_equal(y, run_grid(caches, f, 4, 3, seed=7))
    s = decompose(y[0], f)
    assert sum(s["terms"].values()) == pytest.approx(1)
    assert 0 <= sign_change(y[0] - y[1], (0, 0, 0, 0)) <= 1
