from geoval.fetch_france_second import RAW, OUT, draw
from geoval import fetch_france as first


def make():
    return {f"{r}_0": [{"region": f"{r}_0", "km": [r, k]} for k in range(4 + r % 3)] for r in range(30)}


def test_draw_skips_used_regions_and_keeps_the_mix():
    by, steep = make(), {f"{r}_0" for r in range(8)}
    used = {s["region"] for s in draw(by, steep, set(), 42)[0]}
    picked, left = draw(by, steep, used, 43)
    regions = {s["region"] for s in picked}
    assert len(picked) == 24 and len(regions) == 8 and not regions & used
    assert len(regions & steep) == 3 and left == (5, 17)
    assert len({tuple(s["km"]) for s in picked}) == 24
    assert picked == draw(by, steep, used, 43)[0]


def test_new_folders_differ_from_the_first():
    assert RAW != first.RAW and OUT != first.OUT


def test_seam_ratio_sees_a_jump():
    import numpy as np
    from geoval.france_quality import seam
    z = np.random.default_rng(0).normal(0, 0.1, (400, 400))
    assert all(0.8 < r < 1.25 for r in seam(z, 100))
    z[:, 200:] += 5
    z[:, 100:] += 5
    z[:, 300:] += 5
    assert seam(z, 100)[0] > 5
