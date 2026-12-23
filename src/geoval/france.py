"""IGN LiDAR HD: find 1 km tiles with their survey dates and average them to the study grid.

Heights stay in NGF-IGN69. Conversion to EGM2008 is a separate, logged step.
"""
import json
import urllib.parse
import urllib.request

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

WFS = "https://data.geopf.fr/wfs/ows"
LAYER = "IGNF_LIDAR-HD_METADONNEE:metadata"
GRID_CRS = "EPSG:3035"
NODATA = -9999.0


def list_tiles(south, west, north, east, page=1000):
    """Tiles touching a latitude and longitude box: id, survey start and end, height system, surface model URL."""
    tiles, start = [], 0
    while True:
        query = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=LAYER, COUNT=page, STARTINDEX=start,
                     OUTPUTFORMAT="application/json", SRSNAME="EPSG:4326",
                     BBOX=f"{south},{west},{north},{east},urn:ogc:def:crs:EPSG::4326")
        with urllib.request.urlopen(f"{WFS}?{urllib.parse.urlencode(query)}", timeout=120) as r:
            found = json.load(r)["features"]
        for f in found:
            p = f["properties"]
            tiles.append({"id": p["coordonnees_nw"], "start": (p["date_debut_acquisition"] or "")[:10],
                          "end": (p["date_fin_acquisition"] or "")[:10], "heights": p["systeme_altimetrique"],
                          "points": p["nombre_points"], "url_dsm": p["url_mns"], "url_dtm": p["url_mnt"]})
        if len(found) < page:
            return tiles
        start += page


def study_grid(bounds, src_crs, cell=30.0):
    """Transform and shape of the study grid cells that fall fully or partly in the bounds."""
    w, s, e, n = transform_bounds(src_crs, GRID_CRS, *bounds, densify_pts=21)
    w, s, e, n = np.floor(w / cell) * cell, np.floor(s / cell) * cell, np.ceil(e / cell) * cell, np.ceil(n / cell) * cell
    return from_origin(w, n, cell, cell), (int(round((n - s) / cell)), int(round((e - w) / cell)))


def average_to_grid(paths, cell=30.0, min_cover=0.95, src_crs=None):
    """Mean height per study cell from one or more tiles. Cells with too little valid cover become NaN.

    Pass src_crs="EPSG:2154" for IGN tiles: their files describe that system incompletely.
    """
    boxes = []
    for p in paths:
        with rasterio.open(p) as src:
            boxes.append(src.bounds)
            crs = src_crs or src.crs
    bounds = (min(b.left for b in boxes), min(b.bottom for b in boxes), max(b.right for b in boxes), max(b.top for b in boxes))
    transform, shape = study_grid(bounds, crs, cell)
    total, cover = np.zeros(shape), np.zeros(shape)
    for p in paths:
        with rasterio.open(p) as src:
            z = src.read(1).astype("float64")
            ok = np.isfinite(z) & (z != (src.nodata if src.nodata is not None else NODATA)) & (z > -500)
            area = abs(src.transform.a * src.transform.e)
            kw = dict(src_transform=src.transform, src_crs=src_crs or src.crs, dst_transform=transform, dst_crs=GRID_CRS,
                      resampling=Resampling.sum)
            for data, target in ((np.where(ok, z, 0.0) * area, total), (ok * area, cover)):
                part = np.zeros(shape)
                reproject(data.astype("float64"), part, **kw)
                target += part
    share = cover / cell**2
    mean = np.divide(total, cover, out=np.full(shape, np.nan), where=cover > 0)
    return np.where(share >= min_cover, mean, np.nan), share, transform
