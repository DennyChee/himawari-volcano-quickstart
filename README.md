# Himawari volcano quickstart

A Jupyter notebook for volcano observatories (and anyone else) to **download, crop, check and plot
Himawari-8/9 AHI imagery** around a volcano, from free public data, on a laptop or a server.

- Choose a volcano: one of 8 Southeast Asian volcanoes with checked crop positions (Awu, Kanlaon,
  Lewotobi Laki-laki, Marapi, Merapi, Mayon, Ruang, Semeru) or **any latitude/longitude** in the Himawari view.
- Choose times (UTC): one time, a list, or a period at 10/20/30/60-min steps, day or night only.
- Download Himawari full-disk data (HSD format) from the **NOAA Open Data bucket on AWS** (no account, no
  login). Only the bands and segments you need are fetched. A box around the volcano is cropped and the
  raw files are deleted again (crops are ~0.1-3 MB per time step).
- **Sanity check** the download: file checks, a map with coastline / locator / summit zoom, a coastline
  offset estimate, links to independent viewers.
- **Plot** default channels (B13, B07, B07-B14 hotspot index, B13-B15 split window, true colour, Ash RGB),
  any **band arithmetic** you type (e.g. `B13 - B15`, `(B07 - B14) / 2`), and **RGB composites** where R, G
  and B are each a band or band combination with its own range and gamma (presets: Ash, Night
  Microphysics, true/natural colour, ...).
- Batch quicklooks, GIF animation, and a summit time series saved as CSV.

## Install

Needs [conda](https://docs.conda.io) or [mamba](https://mamba.readthedocs.io) (Miniforge is the easiest).

```bash
git clone https://github.com/DennyChee/himawari-volcano-quickstart.git
cd himawari-volcano-quickstart
conda env create -f notebooks/environment_quickstart.yml      # or: mamba env create -f ...
conda activate himawari_quickstart
jupyter lab                                                    # start it inside the repository folder
```

Then open `notebooks/himawari_volcano_quickstart.ipynb` and run the cells from top to bottom. Cells you are
expected to change are marked **EDIT**. `RUN_DOWNLOAD = True` (default) downloads after showing a size estimate;
with `RUN_DOWNLOAD = False` the notebook only uses crops already on disk and stops at section 5 if there are none.

Disk and network: one 10-minute time step downloads ~25-150 MB (2020 onwards; a few hundred MB before 2020,
when the archive only has whole full-disk files), which is deleted after cropping. The notebook prints an
estimate before downloading. Requests of more than 50 time steps are written out as a batch job instead of
running inside the notebook.

## What is in the repository

```
notebooks/himawari_volcano_quickstart.ipynb    the notebook
notebooks/environment_quickstart.yml           conda environment
scripts/himawari/toolkit/                      notebook logic: request, fetch, scene, maps, sanity
scripts/himawari/download/hsd_download_crop.py HSD download + crop (also used for the thesis data set)
scripts/himawari/common/hsd_as_r21.py          reads crops onto a regular 0.02 deg grid
scripts/common/events.py                       solar zenith angle, Himawari-8/9 switch date
```

## Important caveats

- **No parallax correction.** Elevated summits and especially plumes appear shifted away from the satellite
  (sub-satellite point 140.7 E on the equator) by about height x tan(view zenith angle). The notebook prints
  the expected summit shift.
- Absolute HSD geolocation can be off by up to ~1 km (east-west); allow for this when comparing pixels with
  Sentinel-2, Landsat or VIIRS.
- Thermal hotspot plots (B07, B07 - B14) are meaningful **at night**; by day sunlit slopes and reflected
  sunlight raise B07. B07 saturates near 400 K over strong lava.
- The split window (B13 - B15 < 0) for ash is weakened by tropical water vapour and ice; SO2 band tests
  (B11 - B13, B10 - B09) are detection hints, not retrievals.
- The 8 listed volcanoes passed a coastline-based location check of the crops; **custom locations have not
  been checked**: use the sanity-check section of the notebook.

## Data and credits

Himawari-8/9 data: Japan Meteorological Agency (JMA), distributed through the NOAA Open Data Dissemination
programme (`noaa-himawari8`, `noaa-himawari9` on AWS). Coastlines: Natural Earth (public domain). HSD reading
and RGB recipe definitions: [satpy](https://satpy.readthedocs.io) (Pytroll).

Developed as part of a PhD thesis chapter on satellite imagery for volcano monitoring in Southeast Asia
(Earth Observatory of Singapore / Nanyang Technological University). Questions and bug reports: please open
a GitHub issue.

## Licence

MIT (see `LICENSE`).
