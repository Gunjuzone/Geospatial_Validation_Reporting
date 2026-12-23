"""Pilot analysis for one country.

Run: python -m geoval.pilot england|netherlands [--check]     (--check loads data and terrain only, no errors)
"""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import stats
from scipy.ndimage import distance_transform_edt, map_coordinates

from geoval.datum import shift_to_egm2008
from geoval.errorcache import build_cache
from geoval.fetch_sites import COARSE, SETUP, SITE
from geoval.metrics import evaluate
from geoval.sobol import sobol_full_grid
from geoval.spatial import PairSample
from geoval.transfer import transfer_range

ROOT = Path(__file__).resolve().parents[2]
N, CELL = SITE // 30, 30
BREAKS = [2, 6, 15]
PRODUCTS = ["gem11", "glo30"]
CRS = {**{k: v["crs"] for k, v in SETUP.items()}, "france": "EPSG:2154"}
FOLDERS = {"france_all": ("france", "france_second")}  # site folders of a set; every other set has one folder of its own name
SEED = 42


def read_france(folder, site):
    """French layers in the same form as the other countries: reference from geoval.france_ref, products from fetch_layers."""
    name = f"{site['x']}_{site['y']}"
    with np.load(folder / f"{name}_layers.npz") as a, np.load(folder / f"{name}_ref.npz") as b:
        layers = {**{k: b[k] for k in ("ref", "ref_share", "dtm")}, **{k: a[k] for k in ("glo30", "water")}}
        return np.stack([layers[k] for k in COARSE]), a["gem11"]


def read_blocks(folder, site):
    coarse, fine = np.empty((len(COARSE), N, N), "float32"), np.empty((2 * N, 2 * N), "float32")
    h = N // 2
    for i in range(2):
        for j in range(2):
            with np.load(folder / f"{site['x']}_{site['y']}_{i}{j}.npz") as z:
                coarse[:, i * h:(i + 1) * h, j * h:(j + 1) * h] = z["coarse"]
                fine[i * N:(i + 1) * N, j * N:(j + 1) * N] = z["gem11"]
    return coarse, fine


def load_site(country, site, open_ground=False):
    folder, country = ROOT / "data/interim/pilot" / country, country.split("_")[0]  # france_second is read as France
    coarse, fine = (read_france if country == "france" else read_blocks)(folder, site)
    d = dict(zip(COARSE, np.where(coarse < -9000, np.nan, coarse).astype(float)))
    quad = np.where(fine < -9000, np.nan, fine).astype(float).reshape(N, 2, N, 2).transpose(0, 2, 1, 3).reshape(N, N, 4)
    seen = np.isfinite(quad).sum(2)
    gem = np.where(seen >= 3, np.nansum(quad, 2) / np.maximum(seen, 1), np.nan)
    ok = (d["ref_share"] >= 0.95) & np.isfinite(d["ref"]) & np.isfinite(gem) & np.isfinite(d["glo30"]) & (d["water"] == 0)
    if open_ground:
        ok &= np.nan_to_num(d["ref"] - d["dtm"], nan=99.0) < 0.3
    # Geoid shift on a 1.2 km lattice, then bilinear to cells.
    k = np.linspace(0, SITE, 9)
    gx, gy = np.meshgrid(site["x"] + k, site["y"] + SITE - k)
    lon, lat = Transformer.from_crs(CRS[country], 4326, always_xy=True).transform(gx.ravel(), gy.ravel())
    lattice = shift_to_egm2008(country, lon, lat, f"{ROOT}/data/raw/geoid/").reshape(9, 9)
    at = (np.arange(N) + 0.5) * CELL / (SITE / 8)
    shift = map_coordinates(lattice, np.meshgrid(at, at, indexing="ij"), order=1)
    # Terrain slope; gaps in the terrain model (buildings) take the nearest height.
    t, gap = d["dtm"], ~np.isfinite(d["dtm"])
    if gap.all():
        raise ValueError("no terrain model")
    if gap.any():
        t = t[tuple(distance_transform_edt(gap, return_distances=False, return_indices=True))]
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(t, CELL))))
    return {"ok": ok, "ref": d["ref"] + shift, "dtm": d["dtm"] + shift, "gem11": gem, "glo30": d["glo30"], "slope": slope, "shift": shift}


def autocovariance(e, ok):
    """Mean product of deviations and pair counts by lag, through Fourier transforms. Returns radial sums."""
    z = np.where(ok, e, 0.0)
    f, m = np.fft.rfft2(z, (2 * N, 2 * N)), np.fft.rfft2(ok.astype(float), (2 * N, 2 * N))
    s = np.fft.irfft2(f * np.conj(f), (2 * N, 2 * N))
    c = np.fft.irfft2(m * np.conj(m), (2 * N, 2 * N))
    lag = np.fft.fftfreq(2 * N, 1 / (2 * N))
    r = np.rint(np.hypot(lag[:, None], lag[None, :])).astype(int).ravel()
    keep = r < N
    return np.bincount(r[keep], s.ravel()[keep], N), np.bincount(r[keep], c.ravel()[keep], N)


def interval_score(y, mid, half, alpha=0.05):
    return 2 * half + 2 / alpha * np.maximum(np.abs(y - mid) - half, 0)


def held_out(cache, pairs, size):
    """Test 2 for one product. Every range uses the other regions only. Returns summary per range."""
    y, g, rng = cache.block_mean(), cache.group, np.random.default_rng(SEED)
    regions, rows = np.unique(g), {}
    for r in regions:
        out = g == r
        fit = evaluate(cache.take(np.flatnonzero(~out)))
        cells = cache.counts[~out].sum()
        t, m = y[~out], int((~out).sum())
        tr = transfer_range(t, g[~out])
        ranges = {"pixel": (fit["me"], 1.96 * fit["rmse"] / np.sqrt(cells)), "rmse": (0.0, fit["rmse"]),
                  "plain block": (t.mean(), stats.t.ppf(0.975, m - 1) * t.std(ddof=1) * np.sqrt(1 + 1 / m)),
                  "spatial": (fit["me"], 1.96 * pairs.sd(size, r, True)["sd"]),
                  "spatial, ordinary": (fit["me"], 1.96 * pairs.sd(size, r, False)["sd"]), "transfer": (tr["center"], tr["half_width"])}
        for name, (mid, half) in ranges.items():
            rows.setdefault(name, []).append((np.sum(np.abs(y[out] - mid) <= half), out.sum(), half, interval_score(y[out], mid, half).sum()))
    draws = rng.integers(0, len(regions), (2000, len(regions)))
    result = {}
    for name, v in rows.items():
        hit, n, half, score = np.array(v, float).T
        boot = hit[draws].sum(1) / n[draws].sum(1)
        result[name] = {"coverage": hit.sum() / n.sum(), "coverage_95": list(np.percentile(boot, [2.5, 97.5])),
                        "worst_region": (hit / n).min(), "mean_half_width": half.mean(), "interval_score": score.sum() / n.sum()}
    return result


def few_regions(cache, sizes=(3, 5, 8, 12), n_draw=500):
    """Ranges from a few random regions, tested on blocks of all regions left out. Coverage, half-width, interval score."""
    y, g, rng = cache.block_mean(), cache.group, np.random.default_rng(SEED)
    n, square = cache.cum0[:, :, -1].sum(1), cache.cum2[:, :, -1].sum(1)
    regions, result = np.unique(g), {}
    for k in sizes:
        if k >= len(regions):
            continue
        rows = {"rmse": [], "plain block": [], "transfer": []}
        for _ in range(n_draw):
            use = np.isin(g, rng.choice(regions, k, replace=False))
            t, m, tr = y[use], int(use.sum()), transfer_range(y[use], g[use])
            ranges = {"rmse": (0.0, np.sqrt(square[use].sum() / n[use].sum())),
                      "plain block": (t.mean(), stats.t.ppf(0.975, m - 1) * t.std(ddof=1) * np.sqrt(1 + 1 / m)),
                      "transfer": (tr["center"], tr["half_width"])}
            for name, (mid, half) in ranges.items():
                rows[name].append(((np.abs(y[~use] - mid) <= half).mean(), half, interval_score(y[~use], mid, half).mean()))
        result[k] = {name: np.mean(v, 0).tolist() for name, v in rows.items()}
    return result


def main(country, check=False, open_ground=False):
    listing = json.loads((ROOT / "data/interim/pilot" / country / "sites.json").read_text())
    sites = [(s, load_site(country, s, open_ground)) for s in listing["sites"]]
    usable = np.array([a["ok"].mean() for _, a in sites])
    print(country, "sites", len(sites), "regions", len({s["region"] for s, _ in sites}), "usable cells %.1f%% (lowest site %.1f%%)" % (100 * usable.mean(), 100 * usable.min()))
    print("shift to EGM2008 %.2f to %.2f m" % (min(a["shift"].min() for _, a in sites), max(a["shift"].max() for _, a in sites)))
    slopes = np.concatenate([a["slope"][a["ok"]] for _, a in sites])
    print("slope class shares", np.round(np.bincount(np.digitize(slopes, BREAKS), minlength=4) / slopes.size, 4))
    if check:
        return
    # Block size: distance at which the correlation of errors within sites falls below 0.1.
    cov, reach = {}, {}
    for p in PRODUCTS:
        s, c = np.zeros(N), np.zeros(N)
        for _, a in sites:
            if a["ok"].sum() < 1000:
                continue
            e = a[p] - a["ref"]
            q = autocovariance(np.nan_to_num(e - e[a["ok"]].mean()), a["ok"])
            s, c = s + q[0], c + q[1]
        rho = (s / np.maximum(c, 1)) / (s[0] / c[0])
        reach[p] = float(np.argmax(rho < 0.1) * CELL) if (rho < 0.1).any() else float("inf")
        cov[p] = (s, c)
    need = max(reach.values())
    size = next((b for b in (1200, 2400, 4800) if b >= need), 4800)
    if open_ground:
        size = {"england": 1200, "netherlands": 2400}[country]
    print("correlation under 0.1 at (m)", reach, "block size", size)
    # Blocks
    n = size // CELL
    rows = {k: [] for k in ["block", "terrain", "slope"] + PRODUCTS}
    group, total = [], 0
    for s, a in sites:
        for i, j in product(range(N // n), repeat=2):
            cut = (slice(i * n, (i + 1) * n), slice(j * n, (j + 1) * n))
            ok = a["ok"][cut]
            total += 1
            if ok.mean() < (0.25 if open_ground else 0.5):
                continue
            rows["block"].append(np.full(ok.sum(), len(group)))
            rows["terrain"].append(np.digitize(a["slope"][cut][ok], BREAKS))
            rows["slope"].append(a["slope"][cut][ok].mean())
            for p in PRODUCTS:
                rows[p].append((a[p] - a["ref"])[cut][ok])
            group.append(s["region"])
    group, mean_slope = np.array(group), np.array(rows.pop("slope"))
    flat = {k: np.concatenate(v) for k, v in rows.items()}
    caches = {p: build_cache(flat[p], flat["block"], flat["terrain"], group, 4, limit=150.0, width=0.1) for p in PRODUCTS}
    class_count = caches[PRODUCTS[0]].counts.sum(2)
    lo, hi = np.quantile(mean_slope, [1 / 3, 2 / 3])
    mixes = {"as sampled": None, "flat": class_count[mean_slope <= lo].sum(0), "steep": class_count[mean_slope >= hi].sum(0)}
    print("blocks kept", len(group), "of", total, "cells", flat["block"].size, "outside histogram", {p: c.n_clipped for p, c in caches.items()})
    # Test 1
    factors = {"bias": ["none", "region", "block"], "weighting": ["pixel", "block"], "outlier": ["none", "fixed", "sd"], "class_share": list(mixes)}
    rmse, nmad, kept = (np.empty((2, 3, 2, 3, 3)) for _ in range(3))
    for pi, p in enumerate(PRODUCTS):
        for pos in product(range(3), range(2), range(3), range(3)):
            c = {k: v[q] for (k, v), q in zip(factors.items(), pos)}
            r = evaluate(caches[p], **{**c, "class_share": mixes[c["class_share"]]})
            rmse[(pi,) + pos], nmad[(pi,) + pos], kept[(pi,) + pos] = r["rmse"], r["nmad"], r["kept"]
    gap = rmse[0] - rmse[1]
    sums = {p: (c.cum0[:, :, -1].sum(1), c.cum2[:, :, -1].sum(1)) for p, c in caches.items()}
    rng, boot = np.random.default_rng(SEED), []
    members = [np.flatnonzero(group == r) for r in np.unique(group)]
    for _ in range(1000):
        i = np.concatenate([rng.choice(m, len(m)) for m in members])
        a, b = (np.sqrt(sums[p][1][i].sum() / sums[p][0][i].sum()) for p in PRODUCTS)
        boot.append(a - b)
    shares = sobol_full_grid(gap, list(factors))
    test1 = {"baseline_gap": gap[0, 0, 0, 0], "gap_95": list(np.percentile(boot, [2.5, 97.5])), "bootstrap_se": np.std(boot, ddof=1),
             "sd_over_54": gap.std(), "gap_range": [gap.min(), gap.max()],
             "sign_differs": float((np.sign(gap) != np.sign(gap[0, 0, 0, 0])).mean()), "passes": bool(gap.std() >= np.std(boot, ddof=1)),
             "sobol_first": shares["first"], "sobol_total": shares["total"], "lowest_share_kept": kept.min()}
    plain = gap[:, :, :, 0]
    test1["reporting choices only"] = {"sd_over_18": plain.std(), "range": [plain.min(), plain.max()],
                                       "sign_differs": float((np.sign(plain) != np.sign(plain[0, 0, 0])).mean()),
                                       "sobol_first": sobol_full_grid(plain, list(factors)[:3])["first"]}
    # Test 2
    test2, spatial = {}, {}
    for p in PRODUCTS:
        valid = np.array([a["ok"] for _, a in sites])
        errors = np.array([a[p] - a["ref"] for _, a in sites], "float32")
        pairs = PairSample(errors, valid, [s["x"] for s, _ in sites], [s["y"] for s, _ in sites], [s["region"] for s, _ in sites], CELL, seed=SEED)
        test2[p] = held_out(caches[p], pairs, size)
        spatial[p] = {name: {**pairs.sd(size, None, flag), **{k: np.asarray(v).tolist() for k, v in pairs.fit(None, flag).items()}}
                      for name, flag in (("dowd", True), ("ordinary", False))}
        tr = transfer_range(caches[p].block_mean(), group)
        test2[p]["all regions"] = {k: float(v) for k, v in tr.items()}
    base = {p: {k: float(v) for k, v in evaluate(caches[p]).items()} for p in PRODUCTS}
    for p in PRODUCTS:
        dev = np.abs(flat[p] - np.median(flat[p]))
        base[p]["nmad"] = float(1.4826 * np.median(dev))
    few = {p: few_regions(caches[p]) for p in PRODUCTS}
    out = ROOT / "outputs/runs" / f"2026-12-23_pilot_{country}{'_open' if open_ground else ''}_spatialfix"
    out.mkdir(parents=True, exist_ok=True)
    record = {"country": country, "open_ground": open_ground, "block_size": size, "reach": reach, "blocks": len(group), "cells": int(flat["block"].size), "baseline": base,
              "mixes": {k: None if v is None else [float(q) for q in v / v.sum()] for k, v in mixes.items()}, "test1": test1, "test2": test2, "few_regions": few,
              "variogram": spatial, "seed": SEED, "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in
              ["src/geoval/pilot.py", "src/geoval/metrics.py", "src/geoval/transfer.py", "src/geoval/spatial.py"]}}
    (out / "result.json").write_text(json.dumps(record, indent=1, default=float))
    np.savez(out / "grid.npz", rmse=rmse, nmad=nmad, kept=kept)
    print(json.dumps({k: record[k] for k in ("baseline", "mixes", "test1")}, indent=1, default=lambda v: round(float(v), 4)))
    for p, v in few.items():
        for k, q in v.items():
            print(p, k, "regions", {n: [round(float(x), 3) for x in w] for n, w in q.items()}, "[coverage, half-width, interval score]")
    for p, v in test2.items():
        for name, r in v.items():
            print(p, name, {k: np.round(q, 3).tolist() for k, q in r.items()})


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv, "--open" in sys.argv)
