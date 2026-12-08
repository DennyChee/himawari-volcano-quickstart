# Usage:       import sys; sys.path.insert(0, "<repo>/scripts/himawari")
#              from toolkit import request, fetch, scene, maps, sanity
# Description: Small Himawari-8/9 AHI toolkit behind notebooks/himawari_volcano_quickstart.ipynb:
#              choose a volcano and times, download + crop HSD data from the public NOAA AWS
#              bucket (reusing scripts/himawari/download/hsd_download_crop.py), sanity-check the
#              crops, and plot single bands, band arithmetic and RGB composites.
# Date:        2026-12-08
#
# Modules:
#   request  - volcanoes, time slots, day/night filter, HSD segments, download-volume estimate
#   fetch    - download + crop (in the notebook, or a slot CSV + command for batch runs)
#   scene    - load a crop, safe band expressions ("B13 - B15"), RGB recipes and presets
#   maps     - coastline basemap (no cartopy), single-expression and RGB plots, batch, GIF, time series
#   sanity   - file-level checks, visual check figure, coastline offset fit, external viewer links
