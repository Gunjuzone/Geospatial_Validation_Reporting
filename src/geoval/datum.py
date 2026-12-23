"""Convert national heights to EGM2008 with explicit geoid grids.

H(EGM2008) = H(national) + N(national geoid) - N(EGM2008). Both grids give height above the GRS80 or WGS84 ellipsoid.
The small difference between ETRS89 and WGS84 ellipsoidal heights is ignored. Direct vertical conversion in PROJ is not
used because it can return heights unchanged without an error.
"""
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

CDN = "/vsicurl/https://cdn.proj.org/"
GRIDS = {"england": "uk_os_OSGM15_GB.tif", "netherlands": "nl_nsgi_nlgeo2018.tif", "france": "fr_ign_RAF20.tif"}
EGM2008 = "us_nga_egm08_25.tif"


def sample_grid(name, lon, lat, folder=CDN):
    """Bilinear geoid height (m) at longitude and latitude. Raises if any point is outside the grid or has no data."""
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    with rasterio.open(f"{folder}{name}") as src:
        col, row = ~src.transform * (lon, lat)
        col, row = col - 0.5, row - 0.5
        r0, r1 = int(np.floor(row.min())), int(np.floor(row.max())) + 2
        c0, c1 = int(np.floor(col.min())), int(np.floor(col.max())) + 2
        if r0 < 0 or c0 < 0 or r1 > src.height or c1 > src.width:
            raise ValueError(f"Points fall outside {name}.")
        z = src.read(1, window=((r0, r1), (c0, c1))).astype(float)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
    out = map_coordinates(z, [row - r0, col - c0], order=1, mode="nearest")
    if not np.isfinite(out).all() or (np.abs(out) > 120).any():
        raise ValueError(f"No valid geoid height in {name} for some points.")
    return out


def shift_to_egm2008(country, lon, lat, folder=CDN):
    """Value to add to a national height to get an EGM2008 height (m)."""
    return sample_grid(GRIDS[country], lon, lat, folder) - sample_grid(EGM2008, lon, lat, folder)
