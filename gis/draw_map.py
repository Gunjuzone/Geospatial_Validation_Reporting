"""Site map drawn with ArcGIS Pro (run with its own Python). Starts from Esri's blank project; touches no other project."""
import os
import shutil
import sys

import arcpy

ROOT = sys.argv[1]
GIS = os.path.join(ROOT, "outputs", "gis")
GDB = os.path.join(GIS, "map.gdb")
SR = arcpy.SpatialReference(3035)
BLANK = os.path.join(arcpy.GetInstallInfo()["InstallDir"], r"Resources\ArcToolBox\Services\routingservices\data\Blank.aprx")
BREAKS = [-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 99]
COLORS = ["0e3d7e", "2370cd", "6aabf1", "b6d5f8", "f4f4f2", "f7c1bb", "ee8580", "d23c3d", "861a1f"]
# name: extent in EPSG:3035 (km), width of the map frame in mm
FRAMES = {"overview": ((3160, 2200, 4330, 3720), 92), "netherlands": ((3865, 3080, 4145, 3400), 50)}

arcpy.env.overwriteOutput = True
arcpy.env.outputCoordinateSystem = SR
if arcpy.Exists(GDB):
    arcpy.management.Delete(GDB)
arcpy.management.CreateFileGDB(GIS, "map.gdb")


def rgb(h, a=100):
    return {"RGB": [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]}


units = os.path.join(ROOT, r"data\raw\natural_earth\ne_10m_admin_0_map_units\ne_10m_admin_0_map_units.shp")
box = arcpy.Polygon(arcpy.Array([arcpy.Point(x, y) for x, y in ((-14, 38), (22, 38), (22, 62), (-14, 62))]), arcpy.SpatialReference(4326))
land = arcpy.analysis.Clip(units, box, os.path.join(GDB, "land"))
study = arcpy.analysis.Select(land, os.path.join(GDB, "study"), "NAME IN ('England', 'Netherlands', 'France')")
print("study units", [r[0] for r in arcpy.da.SearchCursor(study, ["NAME"])])
relief = arcpy.sa.Hillshade(arcpy.sa.Con(arcpy.Raster(os.path.join(ROOT, r"data\interim\relief_1km.tif")) > 0, os.path.join(ROOT, r"data\interim\relief_1km.tif"), 0), 315, 45, "NO_SHADOWS", 6)
shade = arcpy.sa.ExtractByMask(relief, land)
shade.save(os.path.join(GDB, "shade"))
sites = arcpy.management.XYTableToPoint(os.path.join(GIS, "sites.csv"), os.path.join(GDB, "sites"), "x", "y", None, SR)

path = os.path.join(GIS, "sites_map.aprx")
shutil.copy(BLANK, path)
project = arcpy.mp.ArcGISProject(path)
m = project.createMap("Sites", "MAP")
m.spatialReference = SR
for old in m.listLayers():
    m.removeLayer(old)


def fill(source, name, color, line, width):
    lyr = m.addDataFromPath(str(source))
    lyr.name = name
    s = lyr.symbology
    s.renderer.symbol.color = rgb(*color)
    s.renderer.symbol.outlineColor = rgb(*line)
    s.renderer.symbol.outlineWidth = width
    lyr.symbology = s
    return lyr


m.addDataFromPath(os.path.join(GDB, "shade"))
fill(land, "Other land", ("ffffff", 62), ("c9ccd1", 100), 0.3)
fill(study, "Study countries", ("ffffff", 0), ("4a4f57", 100), 0.7)
for field in ("gem11", "glo30"):
    for lyr in m.listLayers("Sites*"):
        m.removeLayer(lyr)
    lyr = m.addDataFromPath(str(sites))
    lyr.name = "Sites"
    lyr.definitionQuery = f"{field} > -9000"  # sites without a final run are not drawn
    s = lyr.symbology
    s.updateRenderer("GraduatedColorsRenderer")
    s.renderer.classificationField = field
    s.renderer.breakCount = len(BREAKS)
    for b, up, c in zip(s.renderer.classBreaks, BREAKS, COLORS):
        b.upperBound = up
        b.symbol.applySymbolFromGallery("Circle 1")
        b.symbol.color = rgb(c)
        b.symbol.outlineColor = rgb("191919")
        b.symbol.outlineWidth = 0.35
        b.symbol.size = 4.2
    lyr.symbology = s
    for name, ((x0, y0, x1, y1), width) in FRAMES.items():
        height = width * (y1 - y0) / (x1 - x0)
        layout = project.createLayout(width, height, "MILLIMETER", f"{name}_{field}")
        frame = layout.createMapFrame(arcpy.Polygon(arcpy.Array([arcpy.Point(*q) for q in ((0, 0), (0, height), (width, height), (width, 0))])), m, name)
        frame.camera.setExtent(arcpy.Extent(x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000, spatial_reference=SR))
        cim = frame.getDefinition("V3")
        if cim.graphicFrame and cim.graphicFrame.borderSymbol:
            cim.graphicFrame.borderSymbol = None
        frame.setDefinition(cim)
        layout.exportToPNG(os.path.join(GIS, f"map_{name}_{field}.png"), resolution=600)
        print("exported", name, field, layout.pageWidth, round(height, 1), "scale", round(frame.camera.scale))
project.save()
