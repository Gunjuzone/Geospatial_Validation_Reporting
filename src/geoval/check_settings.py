"""Checks of settings: the number of redraws of regions, and the limit that defines open ground.

Run: python -m geoval.check_settings draws|limit|verdicts      (writes outputs/runs/check_<name>.json)
All checks were made after the final results were known. They change no setting.
"""
import json
import sys

import numpy as np

from geoval.blocks import SIMPLE, Blocks, across, cut, derive, held_out, summarize
from geoval.final import CELL, LANDS, MAIN_SIZES, OUT, PRODUCTS, SIZES, gaps, in_kept_blocks, load, stats_of

RUNS = {"england": "england", "netherlands": "netherlands", "france": "france_all"}
DRAWS, SEEDS, LIMITS = (250, 500, 1000, 2000, 4000, 8000, 16000), 20, (0.2, 0.3, 0.5, 1.0)


def hidden_hits(b):
    """Blocks per region, and hits of each simple range, each region hidden in turn."""
    n, hit = [], {k: [] for k in SIMPLE}
    for r in np.unique(b.region):
        out = b.region == r
        n.append(out.sum())
        for k, (c, h) in derive(b.take(~out), b.n[out]).items():
            hit[k].append((np.abs(b.mean[out] - c) <= h).sum())
    return np.array(n), {k: np.array(v) for k, v in hit.items()}


def draws():
    """Spread of the interval limits over seeds, for the RMSE difference (m) and for coverage (points), and changes of verdict."""
    cases = []
    for name in RUNS.values():
        data = np.load(OUT / f"final_{name}_blocks.npz")
        for land in LANDS:
            t = {p: Blocks(*(data[f"{p} {land} 1200|{f}"] for f in ("n", "s1", "s2", "slope", "region"))) for p in PRODUCTS}
            a, b = (t[p] for p in PRODUCTS)
            parts = [np.array([v[t_.region == r].sum() for r in np.unique(t_.region)]) for t_ in (a, b) for v in (t_.n, t_.s2)]
            cases.append(("gap", f"{name} {land}", parts))
            for p in PRODUCTS:
                for size in SIZES:
                    bl = Blocks(*(data[f"{p} {land} {size}|{f}"] for f in ("n", "s1", "s2", "slope", "region")))
                    n, hit = hidden_hits(bl)
                    cases += [("coverage", f"{name} {land} {p} {size} {k}", (n, v)) for k, v in hit.items()]
    result = {}
    for d in DRAWS:
        sd, verdicts = {"gap": [], "coverage": []}, []
        for kind, label, v in cases:
            ends = []
            for seed in range(SEEDS):
                pick = np.random.default_rng(1000 + seed).integers(0, len(v[0]), (d, len(v[0])))
                s = [x[pick].sum(1) for x in v]
                y = np.sqrt(s[1] / s[0]) - np.sqrt(s[3] / s[2]) if kind == "gap" else 100 * s[1] / s[0]
                ends.append(np.percentile(y, [2.5, 97.5]))
            ends = np.array(ends)
            sd[kind].append(ends.std(0, ddof=1).max())
            verdict = np.sign(ends).sum(1) if kind == "gap" else ends[:, 1] < 95
            if len(np.unique(verdict)) > 1:
                verdicts.append(label)
        result[d] = {k: {"median": float(np.median(v)), "largest": float(np.max(v))} for k, v in sd.items()} | {"cases with a changed verdict": verdicts, "cases": len(cases)}
        print(d, result[d], flush=True)
    return result


def limit():
    """Open-ground results at 1.2 km for other limits of surface minus terrain."""
    result, k = {}, 1200 // CELL
    for country, name in RUNS.items():
        d = load(name)
        above = np.nan_to_num(d["ref"] - d["dtm"], nan=99.0)
        for x in LIMITS:
            ok = d["ok"] & (above < x)
            cells = in_kept_blocks(ok, k, LANDS["open"])
            t = {p: cut(d["error"][p], ok, d["slope"], d["region"], k, LANDS["open"]) for p in PRODUCTS}
            row = {"share": float(ok.sum() / d["ok"].sum()), "gap": gaps(t)["rmse_gap"]}
            for p in PRODUCTS:
                h = held_out(t[p], 1200)["all"]
                row[p] = {k_: float(v) for k_, v in stats_of(d["error"][p][cells]).items()} | {q: [h[q]["coverage"], h[q]["coverage_95"][1], h[q]["half_width"]] for q in ("pixel", "rmse", "transfer")}
            result[f"{country} {x}"] = row
            print(country, x, json.dumps(row, default=float), flush=True)
    return result


def verdicts(many=100000):
    """Repeat every test of coverage with many redraws and list the verdicts that differ from the saved ones.

    The hidden-region test of the two spatial correlation ranges is not repeated, because it needs the cell errors again.
    """
    summarize.__defaults__ = (None, many)
    data = {c: np.load(OUT / f"final_{n}_blocks.npz") for c, n in RUNS.items()}
    saved = {c: json.loads((OUT / f"final_{n}" / "result.json").read_text()) for c, n in RUNS.items()}
    imported = json.loads((OUT / "final_across_all/result.json").read_text())["across"]
    changed, count = [], 0

    def compare(old, new, label):
        nonlocal count
        for k, v in new.items():
            count += 1
            a, b = old[k]["coverage_95"][1], v["coverage_95"][1]
            if (a < 0.95) != (b < 0.95):
                changed.append({"case": f"{label} {k}", "saved upper limit": a, "upper limit with many redraws": b})
    for p in PRODUCTS:
        for land in LANDS:
            for size in SIZES:
                key = f"{p} {land} {size}"
                t = {c: Blocks(*(data[c][f"{key}|{f}"] for f in ("n", "s1", "s2", "slope", "region"))) for c in RUNS}
                for c, b in t.items():
                    new = held_out(b, size)
                    for part in ("all", "flattest third", "steepest third"):
                        compare(saved[c]["ranges"][key][part], new[part], f"{c} {key} {part}")
                if size in MAIN_SIZES:
                    for way, new in across(t, {c: saved[c]["spatial"][key] for c in RUNS}).items():
                        compare(imported[key][way], new, f"{way} {key}")
    print(count, "verdicts repeated;", len(changed), "changed")
    for c in changed:
        print(c)
    return {"draws": many, "verdicts": count, "changed": changed}


if __name__ == "__main__":
    which = sys.argv[1]
    (OUT / f"check_{which}.json").write_text(json.dumps({"draws": draws, "limit": limit, "verdicts": verdicts}[which](), indent=1, default=float))
