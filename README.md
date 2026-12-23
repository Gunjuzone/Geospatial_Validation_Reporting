# Geospatial validation reporting

Code to compare two global surface models, the Google Global Elevation Models at 15 m (GEM-15) and the Copernicus 30 m model (GLO-30), with national airborne LiDAR in England, the Netherlands and France. It measures how reporting choices change the comparison, and tests error ranges in regions that were not used to derive them.

This repository holds scripts only. Data and results are not included.

## Setup

```
conda env create -f environment.yml
conda activate geoval
pytest
```

Downloads from Google Earth Engine need your own account (`earthengine authenticate`).

## Main scripts

Run a module with `bash scripts/run.sh <module> [arguments]`. The first lines of each file give its arguments.

| Module | Purpose |
|---|---|
| `reproduce_england` | Reproduce published England figures for GEM-15 v1.0 and GLO-30 |
| `fetch_sites`, `fetch_france`, `fetch_france_second`, `fetch_layers` | Choose test sites and download data |
| `france_check`, `france_quality`, `france_ref` | Check the French LiDAR and average it to 30 m |
| `pilot` | Pilot analysis for one country |
| `final` | Accuracy, sensitivity of reporting choices, and error ranges |
| `check_settings` | Number of redraws and the open-ground limit |
| `tables`, `figures`, `map_layers` | Tables, figures and map layers from saved runs |

`gis/draw_map.py` draws the site map and needs ArcGIS Pro.

## Data sources

GEM-15 (Google), Copernicus DEM GLO-30, Environment Agency LiDAR (England), AHN4 (Netherlands), LiDAR HD (IGN, France) and ESA WorldCover 2021. Each has its own licence and required attribution.

## License

The code is released under the [MIT License](LICENSE). The license does not cover the data. `reproduce_england` follows the sampling method in [Google's GEM-15 code](https://github.com/google-research/google-research/tree/master/gem_15).
