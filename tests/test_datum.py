import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoval.datum import sample_grid


@pytest.fixture
def grid(tmp_path):
    lon = 0.05 + 0.1 * np.arange(50)
    lat = 54.95 - 0.1 * np.arange(50)
    z = (40 + 2 * lon[None, :] - 0.5 * lat[:, None]).astype("float32")
    z[40, 40] = -32768
    with rasterio.open(tmp_path / "g.tif", "w", driver="GTiff", height=50, width=50, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(0, 55, 0.1, 0.1), nodata=-32768) as d:
        d.write(z, 1)
    return f"{tmp_path}/"


def test_bilinear_is_exact_on_a_plane(grid):
    lon, lat = np.array([1.234, 2.5]), np.array([53.21, 52.0])
    assert sample_grid("g.tif", lon, lat, grid) == pytest.approx(40 + 2 * lon - 0.5 * lat, abs=1e-4)


def test_outside_or_missing_points_raise(grid):
    with pytest.raises(ValueError):
        sample_grid("g.tif", 9.0, 52.0, grid)
    with pytest.raises(ValueError):
        sample_grid("g.tif", 4.05, 50.95, grid)
