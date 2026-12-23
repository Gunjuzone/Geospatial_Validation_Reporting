import json

import numpy as np
import pytest

from geoval import final
from geoval.blocks import Blocks, across, crossing, cut, derive, held_out
from geoval.france_ref import average
from geoval.metrics import evaluate


@pytest.fixture(scope="module")
def world():
    """Six regions of three sites. GLO-30 is unbiased and rough; GEM-15 is smoother with a bias that differs by region."""
    rng, side, n = np.random.default_rng(3), 320, 18
    region = np.repeat(np.arange(6), 3)
    slope = np.abs(np.repeat(np.repeat(rng.gamma(1.5, 4, (n, 8, 8)), 40, 1), 40, 2) + rng.normal(0, 0.5, (n, side, side)))
    ok = rng.random((n, side, side)) > 0.1
    above = np.where(np.repeat(np.repeat(rng.random((n, 32, 32)) < 0.6, 10, 1), 10, 2), 0.0, 5.0)
    shift = 0.5 + rng.normal(0, 0.3, 6)[region][:, None, None]
    e = {"gem11": shift + rng.normal(0, 0.8, ok.shape) + 0.1 * above, "glo30": rng.normal(0, 1.5, ok.shape)}
    return {"ok": ok, "open": ok & (above < 0.3), "built": above > 1, "slope": slope, "error": {k: v.astype("float32") for k, v in e.items()},
            "region": region, "region_names": [str(r) for r in range(6)], "x": (region * 100000 + np.tile([0, 10000, 20000], 6)).tolist(), "y": [0] * n}


def test_blocks_match_direct_calculation(world):
    e, ok = world["error"]["gem11"], world["ok"]
    b = cut(e, ok, world["slope"], world["region"], 40, 0.5)
    assert len(b.n) == 18 * 64
    one = ok[1, 40:80, 80:120]
    assert b.mean[64 + 8 + 2] == pytest.approx(e[1, 40:80, 80:120][one].astype(float).mean())
    assert b.region[64 + 10] == 0 and b.n.sum() == ok.sum()
    assert len(cut(e, np.zeros_like(ok), world["slope"], world["region"], 40, 0.5).n) == 0


def test_hidden_region_does_not_shape_its_own_range(world):
    b = cut(world["error"]["gem11"], world["ok"], world["slope"], world["region"], 40, 0.5)
    wild = b.take(np.ones(len(b.n), bool))
    wild.s1 = np.where(b.region == 2, b.s1 + 1000 * b.n, b.s1)
    wild.__post_init__()
    assert derive(b.take(b.region != 2)) == derive(wild.take(wild.region != 2))
    r = held_out(wild, 1200)["all"]["transfer"]
    assert r["worst_region"] == 0


def test_full_country_run(world):
    r, grids, tables = final.analyse(world, sizes=(1200, 4800), main_sizes=(1200,), n_draw=20, per_bin=2000)
    json.dumps(r, default=float)
    ok = world["ok"]
    direct = world["error"]["gem11"][ok].astype(float)
    assert r["table"]["all"]["gem11"]["mae"] == pytest.approx(np.abs(direct).mean())
    assert grids["rmse"][0, 0, 0, 0, 0, 0] == pytest.approx(np.sqrt((direct**2).mean()), abs=2e-3)
    assert grids["me"][0, 0, 0, 0, 0, 0] == pytest.approx(direct.mean(), abs=2e-3)
    for land in ("all", "open"):
        g = r["gaps"][land]
        assert r["table"][land]["gem11"]["rmse"] - r["table"][land]["glo30"]["rmse"] == pytest.approx(g["rmse_gap"]["value"])
    assert r["sobol"]["rmse gap, 108"]["combinations"] == 108 and r["sobol"]["mean error gem11, 36"]["combinations"] == 36
    assert np.abs(grids["me"][:, 2, 0, 0, 0]).max() < 1e-9  # block bias removal sets the mean error to zero
    assert r["sobol"]["abs mean error gap, 36"]["baseline"] > 0  # GEM-15 was made the more biased product
    assert r["ranges"]["gem11 all 1200"]["all"]["pixel"]["coverage"] < 0.5  # region effects make it fail, though less than without the block term
    assert r["ranges"]["gem11 all 1200"]["all"]["transfer"]["coverage"] > 0.85
    assert list(r["few_regions"]["gem11 all 1200"]["curve"]) == [3, 4]  # two regions must be left out of six


def test_across_countries(world):
    b = cut(world["error"]["gem11"], world["ok"], world["slope"], world["region"], 40, 0.5)
    far = b.take(np.ones(len(b.n), bool))
    far.s1 = b.s1 + 50 * b.n
    far.__post_init__()
    r = across({"a": b, "b": b, "c": far}, {c: {"spatial": 1.0} for c in "abc"})
    assert len(r) == 9
    assert r["a -> b"]["transfer"]["coverage"] > 0.9 and r["a -> c"]["transfer"]["coverage"] == 0
    assert "spatial" in r["a -> b"] and "spatial" not in r["a + b -> c"]


def test_crossing_needs_every_larger_number():
    def row(t):
        return {"transfer": {"interval_score": t}, "rmse": {"interval_score": 1.0}}
    assert crossing({3: row(0.9), 4: row(1.2), 5: row(1.0), 6: row(0.8)}, "rmse") == 5
    assert crossing({3: row(0.5), 4: row(1.2)}, "rmse") == "not reached"


def test_average_ignores_gaps():
    z = np.full((60, 60), 7.0)
    z[:30, :15] = np.nan
    mean, share = average(z)
    assert np.allclose(mean, 7) and share[0, 0] == 0.5 and share[1, 1] == 1


def test_pixel_range_covers_when_cells_are_independent():
    """Independent cell errors: about 95% of hidden blocks must fall inside, for blocks of unequal size."""
    rng = np.random.default_rng(0)
    n = rng.integers(50, 1600, 3000).astype(float)
    s1 = 0.4 * n + rng.normal(0, 2, 3000) * np.sqrt(n)
    s2 = rng.chisquare(n - 1) * 4 + s1**2 / n
    b = Blocks(n, s1, s2, rng.random(3000), np.repeat(np.arange(10), 300))
    assert 0.94 < held_out(b, 300)["all"]["pixel"]["coverage"] < 0.96
