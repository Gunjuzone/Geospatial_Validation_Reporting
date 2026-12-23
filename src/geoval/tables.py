"""Results tables for the paper, written from saved final runs only. No number is typed by hand.

Run: python -m geoval.tables      (writes outputs/tables/results_tables.md)
"""
import json

from geoval.pilot import ROOT

RUNS = ROOT / "outputs/runs"
COUNTRIES = {"England": "final_england", "Netherlands": "final_netherlands", "France": "final_france_all"}
FRENCH = {"First 8 regions": "final_france", "Second 8 regions": "final_france_second", "All 16 regions": "final_france_all"}
PRODUCTS = {"gem11": "GEM-15", "glo30": "GLO-30"}
LAND = {"all": "All land", "open": "Open ground", "built": "Built-up"}
RANGES = {"pixel": "Pixel", "rmse": "0 ± RMSE", "plain block": "Plain block", "spatial": "Spatial (Dowd)", "spatial, ordinary": "Spatial (ordinary)", "transfer": "Transfer"}
SIZES = {300: "300 m", 1200: "1.2 km", 4800: "4.8 km"}


def num(v, d=2):
    return f"{v:.{d}f}".replace("-", "−")


def table(head, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def accuracy(runs, lands):
    rows = []
    for name, r in runs.items():
        for land in lands:
            t = r["table"][land]
            for p, label in PRODUCTS.items():
                rows.append([name, LAND[land], f"{100 * t['share_of_valid_cells']:.0f}", label] + [num(t[p][k]) for k in ("mean_error", "rmse", "nmad", "mae")])
    return table(["Sites", "Land", "Cells (%)", "Product", "Mean error", "RMSE", "NMAD", "MAE"], rows)


def differences(runs):
    rows = []
    for name, r in runs.items():
        for land in ("all", "open", "built"):
            g, o = r["gaps"][land], r["sobol"]["other outlier rules"]
            cut = num(o[f"gem11 {land} 15 m"]["rmse"] - o[f"glo30 {land} 15 m"]["rmse"]) if land != "built" else "not run"
            rows.append([name, LAND[land]] + [f"{num(g[k]['value'])} ({num(g[k]['ci95'][0])} to {num(g[k]['ci95'][1])})" for k in ("rmse_gap", "abs_mean_error_gap")] + [cut])
    return table(["Sites", "Land", "RMSE", "Absolute mean error", "RMSE after a 15 m cut"], rows)


def cell(q):
    share = 100 * q["coverage"]
    width = "<0.01" if q["half_width"] < 0.005 else num(q["half_width"])
    mark = "" if q["coverage_95"][1] >= 0.95 else "†"
    return f"{'<0.1' if 0 < share < 0.05 else num(share, 1)}{mark} / {width} / {num(q['interval_score'])}"


def ranges(runs, size, lands=("all", "open")):
    rows = [[name, LAND[land], label] + [cell(r["ranges"][f"{p} {land} {size}"]["all"][k]) for k in RANGES]
            for name, r in runs.items() for land in lands for p, label in PRODUCTS.items()]
    return table(["Sites", "Land", "Product", *RANGES.values()], rows)


def few(runs, product, size=1200):
    rows = []
    for name, r in runs.items():
        for land in ("all", "open"):
            for n, v in r["few_regions"][f"{product} {land} {size}"]["curve"].items():
                rows.append([name, LAND[land], n] + [f"{num(100 * v[k]['coverage'], 1)} / {num(v[k]['half_width'])}" for k in ("transfer", "plain block")])
    return table(["Country", "Land", "Regions used", "Transfer", "Plain block"], rows)


def main():
    runs, french = ({n: json.loads((RUNS / f / "result.json").read_text()) for n, f in s.items()} for s in (COUNTRIES, FRENCH))
    key = ("Each entry: hidden blocks inside the range (%) / half-width (m) / interval score (m; lower is better). "
           "† the 95% interval of the coverage lies wholly below 95%.\n\n")
    parts = ["<!-- Written by src/geoval/tables.py from saved runs. Do not edit by hand. -->\n",
             "**Table 2. Accuracy against LiDAR (m), 30 m cells, every valid cell with equal weight, bias kept, no outliers removed.** Cells: share of the cells compared in "
             "that country.\n\n" + accuracy(runs, LAND),
             "**Table 3. Ranges for the mean error of a 1.2 km block, tested in regions not used to derive them.** " + key + ranges(runs, 1200)]
    regions = runs | {f"France, {k.lower()}": v for k, v in french.items() if "All" not in k}
    parts.append("**Table S4. GEM-15 minus GLO-30 (m), with 95% intervals from redrawing regions.** Negative: GEM-15 is better. The last column removes errors beyond 15 m.\n\n"
                 + differences(regions))
    for i, size in enumerate((300, 4800), 5):
        parts.append(f"**Table S{i}. As Table 3, for blocks of {SIZES[size]}.** " + key + ranges(runs, size))
    parts += ["**Table S7. Number of regions used to build the range, GLO-30, 1.2 km blocks.** Each entry: blocks inside (%) / half-width (m), means over 500 draws.\n\n" + few(runs, "glo30"),
              "**Table S8. France: accuracy (m) in each set of regions.**\n\n" + accuracy(french, LAND),
              "**Table S9. France: ranges for 1.2 km blocks in each set of regions.** " + key + ranges(french, 1200)]
    out = ROOT / "outputs/tables/results_tables.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
