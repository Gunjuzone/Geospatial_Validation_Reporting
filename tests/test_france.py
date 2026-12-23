import numpy as np
import rasterio
from rasterio.transform import from_origin

from geoval.france import average_to_grid


def write(path, z, x0, y0):
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32",
                       crs="EPSG:2154", transform=from_origin(x0, y0, 0.5, 0.5), nodata=-9999.0) as d:
        d.write(z.astype("float32"), 1)


def test_plane_is_averaged_and_seams_and_gaps_are_handled(tmp_path):
    x0, y0, n = 700000.0, 6600000.0, 600
    col = (np.arange(n) + 0.5) * 0.5
    left = 100 + 0.1 * np.broadcast_to(col, (n, n))
    right = left + 0.1 * n * 0.5
    right = right.copy()
    right[:200, 300:500] = -9999
    write(tmp_path / "a.tif", left, x0, y0)
    write(tmp_path / "b.tif", right, x0 + n * 0.5, y0)
    mean, share, tr = average_to_grid([tmp_path / "a.tif", tmp_path / "b.tif"])
    ok = np.isfinite(mean)
    r, c = np.nonzero(ok)
    x, y = rasterio.transform.xy(tr, r, c)
    lx, _ = rasterio.warp.transform("EPSG:3035", "EPSG:2154", x, y)
    assert ok.sum() > 100
    assert np.abs(mean[ok] - (100 + 0.1 * (np.array(lx) - x0))).max() < 0.1
    assert mean[ok].min() > 99
    assert share.max() < 1.02
