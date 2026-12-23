"""File and date checks on the French download, before any height is averaged. Reads no elevation product.

Run: python -m geoval.france_check
"""
import csv
import json
import sys
from collections import Counter, defaultdict

from geoval.fetch_france import OUT, RAW


def main():
    path = RAW / "manifest.csv"
    if not path.exists():
        print("no manifest yet: the download has not finished")
        return 1
    rows = list(csv.DictReader(open(path)))
    expected = {(f["site"], f"{f['x']:04d}_{f['y']:04d}_{k}.tif") for f in json.loads((OUT / "files.json").read_text()) for k in ("mns", "mnt")}
    failed = [(r["site"], r["file"]) for r in rows if not r["sha256"]]
    missing = expected - {(r["site"], r["file"]) for r in rows}
    absent = [q for q in expected if not (RAW / q[0] / q[1]).exists()]
    same = [h for h, n in Counter(r["sha256"] for r in rows if r["sha256"]).items() if n > 1]
    leftover = list(RAW.rglob("*.part"))
    print(f"files listed {len(rows)} of {len(expected)}; failed {len(failed)}; not listed {len(missing)}; not on disk {len(absent)}; partial files {len(leftover)}")
    print("files with identical content:", len(same), [r["site"] + "/" + r["file"] for r in rows if r["sha256"] in same][:8])
    by = defaultdict(list)
    for r in rows:
        by[r["site"]].append(r)
    print("site, files, first survey day, last survey day, tiles without a date, tiles by year")
    for s, v in by.items():
        a, b = [r["survey_start"] for r in v if r["survey_start"]], [r["survey_end"] for r in v if r["survey_end"]]
        years = dict(sorted(Counter(r["survey_start"][:4] for r in v if r["file"].endswith("mns.tif")).items()))
        print(s, len(v), min(a, default="-"), max(b, default="-"), sum(not r["survey_start"] for r in v) // 2, years)
    return 1 if failed or missing or absent else 0


if __name__ == "__main__":
    sys.exit(main())
