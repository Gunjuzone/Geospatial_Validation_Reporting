"""Figures of the paper, drawn from the saved final runs only. Countries without a run are left out.

Run: python -m geoval.figures
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "outputs/runs", ROOT / "outputs/figures"
COUNTRIES, NAMES = ("england", "netherlands", "france"), {"england": "England", "netherlands": "Netherlands", "france": "France"}
SIZES, SIZE_NAMES = (300, 600, 1200, 2400, 4800), ("300 m", "600 m", "1.2 km", "2.4 km", "4.8 km")
BLUE, ORANGE, INK, MUTED, GRID, GREY = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#b9bec6"
MM = 1 / 25.4
WIDTH = 160  # mm: the text width of an A4 page with 25 mm margins, so the figure is placed at full size and the text keeps its size
TEXT, HEAD = 8.5, 10  # points


def style():
    for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
        p = Path("/mnt/c/Windows/Fonts") / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": TEXT, "axes.labelsize": TEXT, "axes.titlesize": TEXT, "xtick.labelsize": TEXT, "ytick.labelsize": TEXT, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#8a8a8a", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 600})


def saved(c):
    """Name of the run that stands for a country or for the cross-country test: the one with all French regions once it exists."""
    return f"final_{c}_all" if (RUNS / f"final_{c}_all/result.json").exists() else f"final_{c}"


def runs():
    return {c: json.loads((RUNS / saved(c) / "result.json").read_text()) for c in COUNTRIES if (RUNS / saved(c) / "result.json").exists()}


def overlaps(fig):
    """Pairs of texts that touch when drawn, and texts that leave the page."""
    from matplotlib.text import Text
    fig.canvas.draw()
    paper, found = fig.bbox, []
    texts = [x for x in fig.findobj(Text) if x.get_visible() and x.get_text().strip()]
    boxes = [(x.get_text().replace("\n", " "), Text.get_window_extent(x)) for x in texts]
    for i, (a, p) in enumerate(boxes):
        if p.x0 < paper.x0 or p.x1 > paper.x1 or p.y0 < paper.y0 or p.y1 > paper.y1:
            found.append((a, "off the page"))
        for b, q in boxes[i + 1:]:
            if min(p.x1, q.x1) - max(p.x0, q.x0) > 0.5 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0.12 * min(p.height, q.height):
                found.append((a, b))
    return found


def save(fig, name):
    print(name, "text problems:", overlaps(fig) or "none")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=600)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def cloud(ax, x, y, half, inside, rng):
    """All blocks as points, spread sideways in proportion to how many share that error."""
    sample = rng.choice(y, min(len(y), 4000), replace=False)
    grid = np.linspace(y.min(), y.max(), 600)
    dens = np.interp(y, grid, gaussian_kde(sample, 0.08)(grid))
    dx = rng.uniform(-1, 1, len(y)) * half * dens / dens.max()
    size, alpha = np.interp(np.log10(len(y)), [2, 5], [5, 0.35]), np.interp(np.log10(len(y)), [2, 5], [0.75, 0.25])
    for mask, color in ((inside, GREY), (~inside, ORANGE)):
        ax.scatter(x + dx[mask], y[mask], s=size, c=color, alpha=alpha if color == GREY else min(1, alpha + 0.25), lw=0, rasterized=True, zorder=2)


PRODUCT_NAMES = {"gem11": "GEM-15", "glo30": "GLO-30"}


def ranges_figure(data, land="all"):
    """Every block against the pixel range and the transfer range. Rows are countries, columns are products.

    The percentages under each cloud come from the test on hidden regions, not from the points drawn.
    """
    rng, n, order = np.random.default_rng(42), len(data), SIZES[::-1]
    height = 14 + 66 * n
    fig, axes = plt.subplots(n, 2, figsize=(WIDTH * MM, height * MM), sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.2, right=0.995, top=1 - 23 / height, bottom=6 / height, hspace=0.27, wspace=0.05)
    for row, (c, r) in enumerate(data.items()):
        z = np.load(RUNS / f"{saved(c)}_blocks.npz")
        means = {(p, s): z[f"{p} {land} {s}|s1"] / z[f"{p} {land} {s}|n"] for p in PRODUCT_NAMES for s in order}
        found = {(p, s): r["ranges"][f"{p} {land} {s}"] for p in PRODUCT_NAMES for s in order}
        bands = [f["from all regions"]["transfer"] for f in found.values()]
        lo, hi = np.percentile(np.concatenate(list(means.values())), [0.15, 99.85])
        lo, hi = min(lo, *(m - h for m, h in bands)), max(hi, *(m + h for m, h in bands))
        span = hi - lo
        for col, (p, name) in enumerate(PRODUCT_NAMES.items()):
            ax = axes[row, col]
            for i, s in enumerate(order):
                y, f = means[p, s], found[p, s]
                (mid, half), (pm, ph) = f["from all regions"]["transfer"], f["from all regions"]["pixel"]
                shown = y >= lo - 0.04 * span  # the rest would run into the percentages
                cloud(ax, i, y[shown], 0.42, (np.abs(y - mid) <= half)[shown], rng)
                ax.fill_between([i - 0.45, i + 0.45], mid - half, mid + half, color=BLUE, alpha=0.13, lw=0, zorder=1)
                for e in (mid - half, mid + half):
                    ax.plot([i - 0.45, i + 0.45], [e, e], color=BLUE, lw=1.5, zorder=4, solid_capstyle="butt")
                for e in (pm - ph, pm + ph):  # width for the median block
                    ax.plot([i - 0.45, i + 0.45], [e, e], color=INK, lw=0.9, zorder=5, solid_capstyle="butt")
                for depth, which, weight in ((0.13, "transfer", "bold"), (0.22, "pixel", "normal")):
                    v = 100 * f["all"][which]["coverage"]
                    ax.text(i, lo - depth * span, f"{v:.0f}%" if v >= 0.95 or v == 0 else "<1%", ha="center", va="center", fontweight=weight)
            if col == 0:
                for depth, label in ((0.13, "in transfer range"), (0.22, "in pixel range")):
                    ax.text(-0.62, lo - depth * span, label, ha="right", va="center", clip_on=False)
                ax.set_ylabel("Mean error of a block (m)")
                ax.yaxis.set_label_coords(-0.17, 0.62)
            ax.plot([-0.5, 4.5], [lo - 0.055 * span] * 2, color="#8a8a8a", lw=0.6)
            ax.axhline(0, color="#8a8a8a", lw=0.5, ls=(0, (4, 3)), zorder=0)
            ax.set_xlim(-0.55, 4.55)
            ax.set_ylim(lo - 0.27 * span, hi + 0.02 * span)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
            ax.set_yticks([v for v in ax.get_yticks() if lo - 0.03 * span <= v <= hi])
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_bounds(lo - 0.03 * span, hi + 0.02 * span)
            ax.set_xticks(range(5), SIZE_NAMES[::-1])
            ax.tick_params(axis="x", length=0, labelbottom=True, pad=1)
            ax.tick_params(axis="y", labelleft=col == 0)
            ax.text(1.0, 1.02, name, transform=ax.transAxes, ha="right", fontweight="bold")
        axes[row, 0].text(0, 1.02, NAMES[c], transform=axes[row, 0].transAxes, fontweight="bold", fontsize=HEAD)
        axes[row, 1].text(0, 1.02, f"{r['sites']} sites, {r['regions']} regions", transform=axes[row, 1].transAxes, color=MUTED)
    handles = [Line2D([], [], marker="o", ls="", ms=4, color=GREY), Line2D([], [], marker="o", ls="", ms=4, color=ORANGE), Line2D([], [], color=BLUE, lw=2), Line2D([], [], color=INK, lw=1.3)]
    fig.legend(handles, ["block inside the transfer range", "block outside it", "transfer range", "pixel range"], ncol=2, loc="upper left",
               bbox_to_anchor=(0.19, 1.0), frameon=False, handletextpad=0.5, columnspacing=1.6, handlelength=1.8)
    save(fig, "fig3_ranges" if land == "all" else f"figS_ranges_{land}")


LEVELS = {"Bias removal": ["none", "per region", "per block"], "Weighting": ["pixels", "blocks"], "Outlier rule": ["none", "50 m cut", "3 SD"],
          "Terrain mix": ["as sampled", "flat", "steep"], "Land": ["all", "open ground"]}


def choices_figure(data):
    """All 108 combinations in order of the RMSE difference, the choices behind each, and the variance shares."""
    n = len(data)
    fig = plt.figure(figsize=(WIDTH * MM, (10 + 74 * n) * MM))
    outer = fig.add_gridspec(n, 1, hspace=0.13, left=0.15, right=0.995, top=1 - 19 / (10 + 74 * n), bottom=0.008)
    for row, (c, r) in enumerate(data.items()):
        g = outer[row].subgridspec(2, 2, height_ratios=[1, 2.1], width_ratios=[2.75, 1], hspace=0.05, wspace=0.05)
        top, grid, bars = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])
        rmse = np.load(RUNS / f"{saved(c)}_grids.npz")["rmse"]
        gap = rmse[0] - rmse[1]
        rank = np.argsort(gap, axis=None, kind="stable")
        y, color = gap.ravel()[rank], np.where(gap.ravel()[rank] < 0, BLUE, ORANGE)
        x, base = np.arange(y.size), int(np.flatnonzero(rank == 0)[0])
        top.vlines(x, 0, y, color=color, lw=1.75)
        top.axhline(0, color=INK, lw=0.7)
        up = y[base] >= 0
        span = y.max() - y.min()
        side = 1 if up else -1  # bars get shorter toward the side the label runs to, so it stays clear of them
        top.annotate("", (base, y[base]), (base, y[base] + side * 0.17 * span),
                     arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": INK, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 1})
        top.text(base + 1.5 * side, y[base] + side * 0.26 * span, "usual practice", ha="right" if up else "left", va="center")
        top.set_ylim(min(y.min(), y[base] - (0 if up else 0.36 * span)) - 0.06 * span, max(y.max(), y[base] + (0.36 * span if up else 0)) + 0.06 * span)
        first = int((y < 0).sum())
        top.text(0.0, 1.03, NAMES[c], transform=top.transAxes, fontweight="bold", fontsize=HEAD)
        top.text(1.0, 1.03, f"GEM-15 has the lower RMSE in {first} of {y.size}", transform=top.transAxes, ha="right", color=MUTED)
        top.set_ylabel("RMSE:\nGEM-15 minus\nGLO-30 (m)")
        top.yaxis.set_label_coords(-0.122, 0.5)
        top.set_yticks([v for v in top.get_yticks() if top.get_ylim()[0] <= v <= top.get_ylim()[1]])
        top.set_xticks([])
        top.spines["bottom"].set_visible(False)
        pos, line, ticks, labels, centers = np.array(np.unravel_index(rank, gap.shape)), 0.0, [], [], []
        for f, (factor, names) in enumerate(LEVELS.items()):
            start = line
            for k, name in enumerate(names):
                on = pos[f] == k
                grid.vlines(x[~on], line - 0.36, line + 0.36, color="#eceef1", lw=1.75)
                grid.vlines(x[on], line - 0.36, line + 0.36, color=color[on], lw=1.75)
                ticks.append(line)
                labels.append(name)
                line += 1
            centers.append(start)
            line += 0.6
        grid.set_yticks(ticks, labels, fontsize=8)
        for a in (grid, bars):
            a.set_ylim(line - 0.7, -0.7)
            a.tick_params(length=0)
            for s in a.spines.values():
                s.set_visible(False)
        grid.set_xticks([])
        bars.set_yticks([])
        for a in (top, grid):
            a.set_xlim(-1, y.size)
        sob = r["sobol"]["rmse gap, 108"]
        f1, ft = (np.array([sob[k][q] for q in ("bias", "weighting", "outlier", "terrain", "land")]) for k in ("first", "total"))
        low = np.array(centers) + 1.05
        bars.barh(low, 100 * ft, height=0.7, color="#d5d9df", lw=0)
        bars.barh(low, 100 * f1, height=0.7, color=INK, lw=0)
        for cy, v, factor in zip(low, ft, LEVELS):
            bars.text(100 * v + 2.5, cy, f"{100 * v:.0f}%" if v >= 0.005 else "<1%", va="center")
            bars.text(0, cy - 1.05, factor, va="center", fontweight="bold")
        bars.set_xlim(0, 125)
        bars.set_xticks([])
        if row == 0:
            bars.text(0, -1.2, "Share of the variation\nin the RMSE difference", color=MUTED, va="bottom")
            fig.legend([Line2D([], [], color=BLUE, lw=4), Line2D([], [], color=ORANGE, lw=4), Line2D([], [], color=INK, lw=4), Line2D([], [], color="#d5d9df", lw=4)],
                       ["GEM-15 has the lower RMSE", "GLO-30 has the lower RMSE", "share of one choice alone", "with its interactions"], ncol=2, loc="upper left",
                       bbox_to_anchor=(0.14, 1.0), frameon=False, handlelength=1.1, columnspacing=1.6)
    save(fig, "fig2_choices")


BREAKS = [-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2]
CLASSES = ["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8", "#f4f4f2", "#f7c1bb", "#ee8580", "#d23c3d", "#861a1f"]  # as in gis/draw_map.py


def typical_site(country="england", product="gem11", k=40):
    """The site, at least 95% valid, whose spread between 1.2 km blocks is the median of its country. No choice by eye."""
    from geoval.final import load
    d = load(country)
    m, side = d["ok"].shape[:2]
    e, ok = np.where(d["ok"], d["error"][product], 0).astype(float), d["ok"]

    def mean(q):
        n = ok.reshape(m, side // q, q, side // q, q).sum((2, 4))
        s = e.reshape(m, side // q, q, side // q, q).sum((2, 4))
        return np.where(n >= q * q / 2, s / np.maximum(n, 1), np.nan)
    spread = np.nanstd(mean(k), axis=(1, 2))
    full = np.flatnonzero(ok.mean((1, 2)) >= 0.95)
    i = int(full[np.argsort(spread[full])[len(full) // 2]])
    return i, {q: mean(q)[i] for q in (1, 10, 40, 160)}, d["region_names"][d["region"][i]], (d["x"][i], d["y"][i])


def map_figure():
    """Site map from ArcGIS Pro beside one site averaged over growing blocks. One color key serves both."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    image = plt.imread(ROOT / "outputs/gis/map_overview_gem11.png")
    i, maps, region, corner = typical_site()
    w, h = WIDTH, 118
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 82 / w, 106.5 / h])
    ax.imshow(image, interpolation="none")
    ax.axis("off")
    ky, kx = image.shape[0] / 1520, image.shape[1] / 1170  # pixels per km; frame 3160 to 4330 km east, 2200 to 3720 km north

    def at(e, n):
        return (e - 3160) * kx, (3720 - n) * ky
    for name, e, n in (("England", 3730, 3565), ("Netherlands", 3900, 3420), ("France", 3720, 2790)):
        ax.text(*at(e, n), name, fontsize=HEAD, fontweight="bold", ha="center")
    x, y = at(3185, 2560)
    ax.plot([x, x + 200 * kx], [y, y], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(x + 100 * kx, y - 12 * ky, "200 km", ha="center", va="bottom")
    fig.text(0.008, 0.975, "a", fontweight="bold", fontsize=11, va="center")
    fig.text(0.03, 0.975, "Mean error of GEM-15 at each test site", va="center")
    from pyproj import Transformer
    sx, sy = Transformer.from_crs(27700, 3035, always_xy=True).transform(corner[0] + 4800, corner[1] + 4800)
    px, py = at(sx / 1000, sy / 1000)
    ax.plot(px, py, "o", ms=8.5, mfc="none", mec=INK, mew=1.3)
    cmap, norm = ListedColormap(CLASSES[1:-1]).with_extremes(under=CLASSES[0], over=CLASSES[-1]), BoundaryNorm(BREAKS, len(CLASSES) - 2)
    cmap.set_bad("#ffffff")
    names = {1: "30 m cells", 10: "300 m blocks", 40: "1.2 km blocks", 160: "4.8 km blocks"}
    size, x0, gap = 34, 88.5, 2.5
    fig.text((x0 - 4) / w, 0.975, "b", fontweight="bold", fontsize=11, va="center")
    fig.text(x0 / w, 0.975, "The circled site, averaged over larger blocks", va="center")
    for q, (step, z) in enumerate(maps.items()):
        a = fig.add_axes([(x0 + (q % 2) * (size + gap)) / w, (h - 13 - size - (q // 2) * (size + 7)) / h, size / w, size / h])
        a.imshow(np.ma.masked_invalid(z), cmap=cmap, norm=norm, interpolation="none", extent=(0, 9.6, 0, 9.6))
        if step > 1:
            for v in np.arange(0, 9.61, step * 0.03):
                a.axhline(v, color="white", lw=0.25 if step == 10 else 0.9)
                a.axvline(v, color="white", lw=0.25 if step == 10 else 0.9)
        a.set_title(names[step], loc="left", pad=2.5)
        if step == 160:
            for r_, c_ in np.ndindex(z.shape):
                a.text(2.4 + 4.8 * c_, 7.2 - 4.8 * r_, f"{z[r_, c_]:+.2f} m".replace("-", "\u2212"), ha="center", va="center", color="white" if abs(z[r_, c_]) > 1 else INK)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    bar = fig.add_axes([x0 / w, 0.165, (2 * size + gap) / w, 0.03])
    for k, color in enumerate(CLASSES):
        bar.add_patch(plt.Rectangle((k, 0), 1, 1, fc=color, ec="white", lw=0.8))
    bar.set_xlim(0, len(CLASSES))
    bar.set_ylim(0, 1)
    bar.set_yticks([])
    bar.set_xticks(range(1, len(CLASSES)), [f"{b:g}".replace("-", "\u2212") for b in BREAKS])
    bar.tick_params(length=0, pad=2, labelsize=8)
    for s in bar.spines.values():
        s.set_visible(False)
    fig.text(x0 / w, 0.03, "Mean error (m)\nBlue: model too low. Red: model too high.")
    save(fig, "fig1_map")
    print("site shown", i, "region", region, "corner", corner, "blocks of 4.8 km", np.round(maps[160], 2).tolist())


def limits_figure(data, size=1200):
    """Where the transfer range is weak and how far it can be used: slope, number of regions, other countries."""
    h, n = 205, len(data)
    fig = plt.figure(figsize=(WIDTH * MM, h * MM))
    left, right, gap = 0.215, 0.985, 0.03
    w = (right - left - gap * (n - 1)) / n
    pair = (("gem11", BLUE, -0.16), ("glo30", ORANGE, 0.16))

    def dots(ax, y, found, dy, color):
        lo, hi = (100 * v for v in found["coverage_95"])
        ax.plot([lo, hi], [y + dy] * 2, color=color, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.plot(100 * found["coverage"], y + dy, "o", ms=4.6, color=color, mec="white", mew=0.5, zorder=4)

    def dress(ax, rows, names, lo):
        ax.axvline(95, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(lo, 101.5)
        ax.set_ylim(rows - 0.45, -0.55)
        ax.set_yticks(range(rows), names or [""] * rows)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines["left"].set_visible(False)
        for y in range(rows):
            ax.axhline(y, color=GRID, lw=0.5, zorder=0)

    def head(y, letter, text):
        fig.text(0.008, y / h, letter, fontweight="bold", fontsize=11, va="center")
        fig.text(0.04, y / h, text, va="center", fontweight="bold")
    # a: slope
    head(191, "a", "Flat and steep land: share of blocks inside the transfer range")
    for i, (c, r) in enumerate(data.items()):
        ax = fig.add_axes([left + i * (w + gap), 155 / h, w, 26 / h])
        found = [r["ranges"][f"{p} all {size}"] for p, *_ in pair]
        for k, part in enumerate(("flattest third", "all", "steepest third")):
            for f, (_, color, dy) in zip(found, pair):
                dots(ax, k, f[part]["transfer"], dy, color)
        dress(ax, 3, ["flattest third", "all blocks", "steepest third"] if i == 0 else None, 55)
        ax.set_xticks([60, 80, 95], ["60", "80", "95%"])
        ax.text(0, 1.06, NAMES[c], transform=ax.transAxes, fontweight="bold")
    # b: number of regions
    head(141, "b", "How many regions are enough? (GEM-15, all land)")
    for i, (c, r) in enumerate(data.items()):
        curve = r["few_regions"][f"gem11 all {size}"]["curve"]
        x = [int(k) for k in curve]
        for row, (key, scale, base) in enumerate((("coverage", 100, 113), ("half_width", 1, 88))):
            ax = fig.add_axes([left + i * (w + gap), base / h, w, 20 / h])
            for name, color, ls in (("plain block", MUTED, (0, (3, 1.5))), ("transfer", INK, "-")):
                ax.plot(x, [scale * curve[str(k)][name][key] for k in x], color=color, ls=ls, lw=1.6, marker="o", ms=3, mew=0)
            ax.set_xlim(2, 17)
            ax.set_xticks([3, 6, 12, 16], ["3", "6", "12", "16"] if row else [""] * 4)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if row == 0:
                ax.axhline(95, color=INK, lw=0.7, ls=(0, (3, 2)))
                ax.set_ylim(78, 101)
                ax.set_yticks([80, 90, 100], ["80%", "90%", "100%"] if i == 0 else [""] * 3)
                ax.text(0, 1.06, NAMES[c], transform=ax.transAxes, fontweight="bold")
            else:
                top = max(d["few_regions"][f"gem11 all {size}"]["curve"]["3"]["transfer"]["half_width"] for d in data.values())
                ax.set_ylim(0, 1.08 * top)
                ax.set_yticks([0, 2, 4, 6], ["0", "2 m", "4 m", "6 m"] if i == 0 else [""] * 4)
            if i == 0:
                ax.text(-0.36, 0.5, ("blocks\ninside", "half-width\nof range")[row], transform=ax.transAxes, ha="right", va="center")
    fig.text((left + right) / 2, 80.5 / h, "regions used to build the range", ha="center", va="center")
    # c: other countries
    head(71, "c", "Range built in one country, tested in another: share of blocks inside")
    across = json.loads((RUNS / saved("across") / "result.json").read_text())["across"]
    short = {"england": "England", "netherlands": "Netherl.", "france": "France"}
    ways = list(across[f"gem11 all {size}"])
    names = []
    for d in ways:
        a, b = d.split(" -> ")
        names.append(" + ".join(short[q] for q in a.split(" + ")) + " \u2192 " + short[b])
    cl, cw = 0.35, (right - 0.35 - 0.04) / 2
    for j, (land, title) in enumerate((("all", "All land"), ("open", "Open ground"))):
        ax = fig.add_axes([cl + j * (cw + 0.04), 9 / h, cw, 52 / h])
        for k, d in enumerate(ways):
            for p, color, dy in pair:
                dots(ax, k, across[f"{p} {land} {size}"][d]["transfer"], dy, color)
        dress(ax, len(ways), names if j == 0 else None, 45)
        for y in (2.5, 5.5):
            ax.axhline(y, color="#8a8a8a", lw=0.6)
        ax.set_xticks([50, 60, 70, 80, 95], ["50", "60", "70", "80", "95%"])
        ax.text(0, 1.03, title, transform=ax.transAxes, fontweight="bold")
    fig.text(cl - 0.008, 64.5 / h, "built in \u2192 tested in", ha="right", va="center", color=MUTED)
    handles = [Line2D([], [], color=BLUE, marker="o", ms=4.5, lw=1.3), Line2D([], [], color=ORANGE, marker="o", ms=4.5, lw=1.3),
               Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=MUTED, lw=1.6, ls=(0, (3, 1.5)))]
    fig.legend(handles, ["GEM-15", "GLO-30", "transfer range", "plain block range"], ncol=4, loc="upper left", bbox_to_anchor=(0.03, 1.0),
               frameon=False, handlelength=2, columnspacing=1.6)
    save(fig, "fig4_limits")


if __name__ == "__main__":
    style()
    found = runs()
    if (ROOT / "outputs/gis/map_overview_gem11.png").exists():
        map_figure()
    for l in ("all", "open"):
        ranges_figure(found, l)
    choices_figure(found)
    if len(found) == 3 and (RUNS / saved("across") / "result.json").exists():
        limits_figure(found)
    print("drawn for", list(found))
