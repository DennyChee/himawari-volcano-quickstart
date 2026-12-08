# Usage:       from toolkit import sanity
#              table = sanity.check_files(crop_list, volcano, band_list)        # PASS / WARN / FAIL per check
#              sanity.check_figure(crop_path, basemap, out_png="check.png", firms_csv=None)
#              sanity.coastline_offset(crop_path, basemap)                      # gross-error test, day scenes
#              sanity.viewer_links(crop_path)
# Description: Is the download and crop correct? (1) file-level checks of every crop; (2) a visual
#              check figure: clean imagery next to the same imagery with coastline, a locator map and a
#              zoom on the summit (optional FIRMS hotspots); (3) a simple coastline offset fit of the
#              daytime B04 land/sea edge (1 px = 2 km gross-error rule); (4) links to independent viewers.
# Date:        2026-12-08
#
# What is NORMAL (not a crop error), from the chapter's HSD location check (stage P, 2026-12-03):
#   - absolute HSD geolocation has a volcano-dependent EAST offset of 0 to -0.8 km (north ~0), plus
#     +/-0.5 km per scene from illumination;
#   - no parallax correction: an elevated summit appears shifted AWAY from the sub-satellite point
#     (140.7 E, equator) by about elevation x tan(view zenith angle). Plumes shift much more.

import datetime as dt
import os

import matplotlib.pyplot as plt
import numpy as np

from toolkit import maps
from toolkit import request as req
from toolkit import scene as sc

GROSS_ERROR_LIMIT_KM = 2.0     # 1 IR pixel: the chapter's gross-error rule (DC 2026-12-03)
B07_SATURATION_K = 400.0       # B07 saturates near 400 K (Kaneko et al. 2018); flag pixels close to it
CLEAR_SKY_MIN_B13_K = 285.0    # coastline fit: colder B13 pixels are treated as cloud (tropical daytime scenes)


def _status(ok, warn=False):
    """'PASS', 'WARN' or 'FAIL'."""
    return "PASS" if ok and not warn else ("WARN" if ok else "FAIL")


def view_zenith_deg(lat_deg, lon_deg):
    """Satellite view zenith angle (deg) at a surface point, nominal Himawari at 140.7 E (spherical Earth, ~0.1 deg)."""
    earth_radius_km, orbit_radius_km = 6371.0, 42164.0
    cos_central = np.cos(np.radians(lat_deg)) * np.cos(np.radians(lon_deg - req.SUB_SATELLITE_LON_DEG))
    central_rad = np.arccos(cos_central)
    distance_km = np.sqrt(earth_radius_km ** 2 + orbit_radius_km ** 2 - 2 * earth_radius_km * orbit_radius_km * cos_central)
    return float(np.degrees(np.arcsin(orbit_radius_km * np.sin(central_rad) / distance_km)))


def expected_summit_parallax_km(volcano):
    """Apparent horizontal shift (km) of the summit away from the sub-satellite point: elevation x tan(VZA)."""
    return volcano["elev_m"] / 1000.0 * np.tan(np.radians(view_zenith_deg(volcano["lat_deg"], volcano["lon_deg"])))


def check_one_file(crop_path, volcano, band_list, half_width_deg=0.65):
    """
    File-level checks of one crop. Output: list of dicts {check, status, detail}.
    """
    from netCDF4 import Dataset
    results = []

    def add(check, status, detail):
        results.append({"file": os.path.basename(crop_path), "check": check, "status": status, "detail": detail})

    try:
        dataset = Dataset(crop_path)
    except OSError as error:
        add("opens", "FAIL", str(error)[:120])
        return results
    with dataset:
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
        missing_attributes = [name for name in ("nominal_slot_utc", "satellite", "bands") if name not in attributes]
        if missing_attributes or "res_2km" not in dataset.groups:
            add("opens", "FAIL", f"not a complete toolkit crop (missing {missing_attributes or 'res_2km group'})")
            return results
        slot_time = dt.datetime.fromisoformat(attributes["nominal_slot_utc"])
        add("opens", "PASS", f"{len(dataset.groups)} resolution groups: {', '.join(dataset.groups)}")
        if "data_gap" in attributes:
            add("data gap", "WARN", attributes["data_gap"])

        # Bands: requested (day/night aware) vs present
        expected_bands, band_set = req.bands_for_slot(slot_time, volcano, band_list)
        present = attributes["bands"].split(",")
        missing = sorted(set(expected_bands) - set(present))
        add("bands", _status(not missing), f"{band_set}: {','.join(present)}" + (f"; MISSING {missing}" if missing else ""))

        # Resolution group per band (pre-2020 B01/B02/B04 are 2 km by design)
        wrong_group = []
        for band in present:
            expected_group = req.hsd.RESOLUTION_GROUP[req.hsd.resolution_code_for(band, slot_time)]
            if expected_group not in dataset.groups or band not in dataset.groups[expected_group].variables:
                wrong_group.append(band)
        add("resolution groups", _status(not wrong_group),
            "as expected" if not wrong_group else f"unexpected group for {wrong_group}")

        # Summit inside the 2 km grid, and margin to the edge
        group_2km = dataset.groups["res_2km"]
        lat_2km = np.ma.filled(group_2km.variables["latitude"][:].astype(float), np.nan)
        lon_2km = np.ma.filled(group_2km.variables["longitude"][:].astype(float), np.nan)
        distance_deg = np.hypot(lat_2km - volcano["lat_deg"], (lon_2km - volcano["lon_deg"]) * np.cos(np.radians(volcano["lat_deg"])))
        row, col = np.unravel_index(np.nanargmin(distance_deg), distance_deg.shape)
        margin_px = min(row, col, lat_2km.shape[0] - 1 - row, lat_2km.shape[1] - 1 - col)
        nearest_km = float(np.nanmin(distance_deg)) * 111.32
        # Local pixel spacing (km): 2 km at nadir, larger off-nadir (e.g. ~3-4 km east-west at Marapi).
        row_inner, col_inner = min(max(row, 1), lat_2km.shape[0] - 2), min(max(col, 1), lat_2km.shape[1] - 2)
        spacing_km = 111.32 * max(abs(lat_2km[row_inner + 1, col_inner] - lat_2km[row_inner - 1, col_inner]) / 2,
                                  abs(lon_2km[row_inner, col_inner + 1] - lon_2km[row_inner, col_inner - 1]) / 2
                                  * np.cos(np.radians(volcano["lat_deg"])))
        # The nearest pixel centre can be at most ~0.71 pixel diagonals away from any point.
        add("summit inside crop", _status(nearest_km <= 0.75 * spacing_km and margin_px >= 5, margin_px < 15),
            f"nearest 2 km pixel {nearest_km:.2f} km from summit (local pixel {spacing_km:.1f} km), "
            f"{margin_px} px from the edge, grid {lat_2km.shape}")

        # Grid size vs requested half width (2 km pixels ~ 0.02 deg near the sub-satellite point, larger off-nadir)
        lat_span_deg = np.nanmax(lat_2km) - np.nanmin(lat_2km)
        crop_half_width = float(attributes.get("crop_half_width_deg", np.nan))
        add("crop extent", _status(lat_span_deg >= 2 * min(crop_half_width, half_width_deg) - 0.1),
            f"latitude span {lat_span_deg:.2f} deg (crop half width {crop_half_width} deg)")

        # Scan time inside the slot
        scan_text = attributes.get("summit_scan_time_utc")
        if scan_text:
            scan_offset_s = (dt.datetime.fromisoformat(scan_text) - slot_time).total_seconds()
            add("scan time", _status(0 <= scan_offset_s <= 600), f"summit scanned {scan_text} UTC ({scan_offset_s:.0f} s after slot)")
        else:
            add("scan time", "FAIL", "summit_scan_time_utc missing")

        # Satellite era
        expected_satellite = req.satellite_for(slot_time)
        add("satellite", _status(attributes["satellite"] == expected_satellite),
            f"{attributes['satellite']} (expected {expected_satellite} for {slot_time:%Y-%m-%d})")

        # Value ranges and NaN fraction per band
        range_problems, nan_notes, saturation_note = [], [], ""
        for band in present:
            values, _lat, _lon, _group = sc.load_native_band(crop_path, band)
            finite = values[np.isfinite(values)]
            nan_percent = 100.0 * (1 - finite.size / values.size)
            if nan_percent > 1:
                nan_notes.append(f"{band} {nan_percent:.0f}% NaN")
            if finite.size == 0:
                continue
            low, high = (180.0, 420.0) if int(band[1:]) >= 7 else (-1.0, 150.0)
            if finite.min() < low or finite.max() > high:
                range_problems.append(f"{band} {finite.min():.1f}..{finite.max():.1f}")
            if band == "B07":
                n_saturated = int(np.sum(finite >= B07_SATURATION_K - 2))
                if n_saturated:
                    saturation_note = f"; B07 near saturation ({B07_SATURATION_K:.0f} K) in {n_saturated} px"
        add("value ranges", _status(not range_problems, bool(saturation_note)),
            ("BT 180-420 K, reflectance 0-150 %" if not range_problems else f"out of range: {range_problems}") + saturation_note)
        # Night crops: B05/B06 reflectance may be NaN or ~0 (no sunlight) -> not a problem.
        # NaN in B07 at night over very cold cloud tops is normal for HSD (counts below the calibration range).
        add("missing values", _status(True, bool(nan_notes)), "none" if not nan_notes else "; ".join(nan_notes)
            + (" (B07 NaN at night in very cold cloud tops is normal)" if any(note.startswith("B07") for note in nan_notes) else ""))

        # Day/night at the summit
        solar_zenith_deg = req.summit_solar_zenith_deg(slot_time, volcano)
        light = "night" if solar_zenith_deg >= 95 else "day" if solar_zenith_deg <= 85 else "twilight"
        add("day/night", "PASS", f"summit SZA {solar_zenith_deg:.0f} deg = {light}"
            + ("; visible bands dark, thermal hotspot plots valid" if light == "night" else
               "; sunlit slopes warm the summit by a few K: thermal hotspots biased" if light == "day" else ""))
    return results


def check_files(crop_list, volcano, band_list, half_width_deg=0.65):
    """
    Run check_one_file on every crop. Output: pandas DataFrame (one row per file x check) and a
    printed summary (count of PASS/WARN/FAIL per check).
    """
    import pandas as pd
    rows = []
    for crop_path in crop_list:
        rows.extend(check_one_file(crop_path, volcano, band_list, half_width_deg))
    table = pd.DataFrame(rows)
    if len(table):
        summary = table.pivot_table(index="check", columns="status", values="file", aggfunc="count", fill_value=0)
        print(summary.to_string())
    return table


def _read_firms(firms_csv, slot_time, extent_deg, window_hours):
    """FIRMS/VIIRS hotspots (lat, lon) inside the extent and within +/- window_hours of the slot; None if no CSV."""
    if not firms_csv:
        return None
    import pandas as pd
    if not os.path.exists(firms_csv):
        raise FileNotFoundError(f"FIRMS CSV not found: {firms_csv}")
    table = pd.read_csv(firms_csv)
    times = pd.to_datetime(table["acq_date"].astype(str) + " " + table["acq_time"].astype(int).astype(str).str.zfill(4),
                           format="%Y-%m-%d %H%M")
    lon_min, lon_max, lat_min, lat_max = extent_deg
    keep = ((abs(times - pd.Timestamp(slot_time)) <= pd.Timedelta(hours=window_hours))
            & table["longitude"].between(lon_min, lon_max) & table["latitude"].between(lat_min, lat_max))
    return table[keep]


def _native_panel(ax, values, latitude_deg, longitude_deg, extent_deg, cmap, value_range, label):
    """pcolormesh of a native fixed-grid band on lon/lat axes (pixels drawn at their true positions)."""
    import warnings
    with warnings.catch_warnings():
        # The fixed grid is not exactly monotonic in lon/lat; 'nearest' cell edges are still a good approximation.
        warnings.filterwarnings("ignore", message="The input coordinates to pcolormesh")
        mesh = ax.pcolormesh(longitude_deg, latitude_deg, values, cmap=cmap, vmin=value_range[0], vmax=value_range[1],
                             shading="nearest", rasterized=True)
    ax.set_xlim(extent_deg[0], extent_deg[1])
    ax.set_ylim(extent_deg[2], extent_deg[3])
    plt.colorbar(mesh, ax=ax, shrink=0.75, label=label)


def check_figure(crop_path, volcano, basemap, out_png=None, firms_csv=None, firms_window_hours=12, zoom_km=15.0):
    """
    Visual check (2 x 3 panels, native resolution, no regridding):
      top:    sharp band clean | sharp band + coastline + summit | locator map (crop box on the region)
      bottom: B13 + coastline  | summit zoom clean              | summit zoom + summit (+ FIRMS)
    Sharp band = B03 (0.5 km) by day, B07 (2 km) by night. Imagery panels are kept clean; marks go on
    the neighbouring panel so they never hide pixels. Output: Figure (saved if out_png).
    """
    from netCDF4 import Dataset
    with Dataset(crop_path) as dataset:
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
    slot_time = dt.datetime.fromisoformat(attributes["nominal_slot_utc"])
    present = attributes["bands"].split(",")
    is_day = req.summit_solar_zenith_deg(slot_time, volcano) <= 85
    sharp_band = "B03" if (is_day and "B03" in present) else "B07"
    sharp_values, sharp_lat, sharp_lon, sharp_group = sc.load_native_band(crop_path, sharp_band)
    b13_values, b13_lat, b13_lon, _ = sc.load_native_band(crop_path, "B13")
    if not np.isfinite(b13_values).any() or not np.isfinite(sharp_values).any():
        print(f"  {os.path.basename(crop_path)}: no valid data (data gap crop) - nothing to check visually")
        return None
    if sharp_band == "B03":
        sharp_range, sharp_cmap, sharp_label = tuple(np.nanpercentile(sharp_values, [1, 99])), "gray", "B03 reflectance (%, no d^2)"
    else:
        sharp_range, sharp_cmap, sharp_label = tuple(np.nanpercentile(sharp_values, [1, 99.5])), "inferno", "B07 BT (K)"
    b13_range = tuple(np.nanpercentile(b13_values, [1, 99]))
    lon_min, lon_max = np.nanmin(b13_lon), np.nanmax(b13_lon)
    lat_min, lat_max = np.nanmin(b13_lat), np.nanmax(b13_lat)
    extent = (lon_min, lon_max, lat_min, lat_max)
    zoom_lat_deg = zoom_km / 111.32
    zoom_lon_deg = zoom_km / (111.32 * np.cos(np.radians(volcano["lat_deg"])))
    zoom_extent = (volcano["lon_deg"] - zoom_lon_deg, volcano["lon_deg"] + zoom_lon_deg,
                   volcano["lat_deg"] - zoom_lat_deg, volcano["lat_deg"] + zoom_lat_deg)
    firms = _read_firms(firms_csv, slot_time, zoom_extent, firms_window_hours)

    figure, axes = plt.subplots(2, 3, figsize=(16, 10.5))
    resolution_text = {"res_0p5km": "0.5 km", "res_1km": "1 km", "res_2km": "2 km"}[sharp_group]
    # (a) sharp band clean, (b) same + coastline + summit
    for ax, with_marks in ((axes[0, 0], False), (axes[0, 1], True)):
        _native_panel(ax, sharp_values, sharp_lat, sharp_lon, extent, sharp_cmap, sharp_range, sharp_label)
        if with_marks:
            basemap.draw_coastline(ax, extent)
            ax.plot(volcano["lon_deg"], volcano["lat_deg"], "^", markerfacecolor="none", markeredgecolor="lime", markersize=8)
        ax.set_title(f"{'(b) ' + sharp_band + ' + coastline (cyan), summit (green)' if with_marks else '(a) ' + sharp_band + ' clean'}"
                     f" - {resolution_text}", fontsize=9)
    # (c) locator
    ax = axes[0, 2]
    region = (volcano["lon_deg"] - 8, volcano["lon_deg"] + 8, volcano["lat_deg"] - 6, volcano["lat_deg"] + 6)
    land = basemap.read("land", region)
    if len(land):
        land.plot(ax=ax, color="0.8", edgecolor="0.4", linewidth=0.4)
    ax.plot([lon_min, lon_max, lon_max, lon_min, lon_min], [lat_min, lat_min, lat_max, lat_max, lat_min], color="red", linewidth=1.2)
    ax.plot(volcano["lon_deg"], volcano["lat_deg"], "^", color="red", markersize=5)
    ax.set_xlim(region[0], region[1])
    ax.set_ylim(region[2], region[3])
    ax.set_title(f"(c) Locator: crop box (red) for {volcano['name']}", fontsize=9)
    # (d) B13 + coastline
    _native_panel(axes[1, 0], b13_values, b13_lat, b13_lon, extent, "gray_r", b13_range, "B13 BT (K)")
    basemap.draw_coastline(axes[1, 0], extent)
    axes[1, 0].set_title("(d) B13 (2 km) + coastline", fontsize=9)
    # (e) zoom clean, (f) zoom + marks
    for ax, with_marks in ((axes[1, 1], False), (axes[1, 2], True)):
        _native_panel(ax, sharp_values, sharp_lat, sharp_lon, zoom_extent, sharp_cmap, sharp_range, sharp_label)
        if with_marks:
            basemap.draw_coastline(ax, zoom_extent)
            ax.plot(volcano["lon_deg"], volcano["lat_deg"], "^", markerfacecolor="none", markeredgecolor="lime",
                    markersize=10, markeredgewidth=1.5, label="summit (catalogue/user position)")
            if firms is not None and len(firms):
                ax.plot(firms["longitude"], firms["latitude"], "s", markerfacecolor="none", markeredgecolor="cyan",
                        markersize=6, label=f"FIRMS hotspots +/-{firms_window_hours} h ({len(firms)})")
            ax.legend(fontsize=7, loc="lower left")
        ax.set_title(f"({'f' if with_marks else 'e'}) Summit zoom +/-{zoom_km:.0f} km{' + marks' if with_marks else ' clean'}", fontsize=9)
    for ax in axes.flat:
        ax.set_aspect(1.0 / np.cos(np.radians(volcano["lat_deg"])))
        ax.set_xlabel("Longitude (deg E)")
        ax.set_ylabel("Latitude (deg N)")
    parallax_km = expected_summit_parallax_km(volcano)
    figure.suptitle(f"Sanity check: {volcano['name']} {slot_time:%Y-%m-%d %H:%M} UTC ({attributes['satellite']}, "
                    f"{'day' if is_day else 'night/twilight'}) - expected summit parallax shift ~{parallax_km:.2f} km "
                    f"away from 140.7E/equator; normal HSD east offset 0 to -0.8 km", fontsize=10)
    figure.tight_layout()
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        figure.savefig(out_png, dpi=maps.FIGURE_DPI)
        print(f"  Saved {out_png}")
    return figure


MIN_CORRELATION_FOR_PASS = 0.5   # weaker fits (bright low cloud / sun glint pulling the match) -> INCONCLUSIVE


def coastline_offset(crop_path, volcano, basemap, max_shift_km=6.0, step_km=0.25, verbose=True):
    """
    Gross-error test of the crop position from the daytime land/sea edge.

    Method:  B04 (0.86 um) is bright over land and dark over sea. Clear pixels (B13 within 8 K of the
             scene's 95th percentile, i.e. not cold cloud) are compared with the Natural Earth land mask
             shifted by (east, north) offsets on a grid of +/- max_shift_km; the offset with the highest
             correlation is the apparent image shift (positive east = image east of the coastline).
             The coastline is at sea level, so there is no parallax term. Natural Earth 10 m accuracy and
             no DEM limit this to a GROSS check: |offset| <= 2 km (1 IR pixel) = PASS.
    Output:  dict (offset_east_km, offset_north_km, peak_correlation, n_clear_land_px, n_clear_sea_px,
             status, note); status 'NOT TESTABLE' at night, without coast, or with too few clear pixels.
    """
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy.spatial import cKDTree

    def result(status, note, **values):
        output = {"offset_east_km": np.nan, "offset_north_km": np.nan, "peak_correlation": np.nan,
                  "n_clear_land_px": 0, "n_clear_sea_px": 0, "status": status, "note": note}
        output.update(values)
        if verbose:
            print(f"  Coastline offset: {status}  {note}")
        return output

    from netCDF4 import Dataset
    with Dataset(crop_path) as dataset:
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
    slot_time = dt.datetime.fromisoformat(attributes["nominal_slot_utc"])
    if req.summit_solar_zenith_deg(slot_time, volcano) > 80 or "B04" not in attributes["bands"].split(","):
        return result("NOT TESTABLE", "needs a daytime scene (SZA <= 80 deg) with B04")
    b04, lat_b04, lon_b04, _group = sc.load_native_band(crop_path, "B04")
    b13, lat_b13, lon_b13, _ = sc.load_native_band(crop_path, "B13")
    # Cloud screen: B13 sampled at each B04 pixel (nearest 2 km pixel).
    valid_b13 = np.isfinite(lat_b13) & np.isfinite(b13)
    tree = cKDTree(np.column_stack([lat_b13[valid_b13], lon_b13[valid_b13]]))
    _distance, nearest = tree.query(np.column_stack([lat_b04.ravel(), lon_b04.ravel()]))
    b13_at_b04 = b13[valid_b13][nearest].reshape(b04.shape)
    # Relative screen (within 8 K of the scene's warm end) AND an absolute floor: tropical clear land/sea
    # by day is ~295-310 K, so anything below CLEAR_SKY_MIN_B13_K is cloud even if the whole scene is cloudy.
    clear = np.isfinite(b04) & (b13_at_b04 >= max(np.nanpercentile(b13, 95) - 8.0, CLEAR_SKY_MIN_B13_K))

    # Land mask on a fine regular grid (0.0025 deg ~ 0.28 km) covering the crop + the shift margin.
    margin_deg = max_shift_km / 100.0 + 0.05
    lon_min, lon_max = np.nanmin(lon_b04) - margin_deg, np.nanmax(lon_b04) + margin_deg
    lat_min, lat_max = np.nanmin(lat_b04) - margin_deg, np.nanmax(lat_b04) + margin_deg
    fine_step_deg = 0.0025
    n_rows, n_cols = int((lat_max - lat_min) / fine_step_deg) + 1, int((lon_max - lon_min) / fine_step_deg) + 1
    land = basemap.read("land", (lon_min, lon_max, lat_min, lat_max))
    if not len(land):
        return result("NOT TESTABLE", "no land polygon in the crop (open sea)")
    land_fine = features.rasterize(((geometry, 1) for geometry in land.geometry), out_shape=(n_rows, n_cols),
                                   transform=from_origin(lon_min, lat_max, fine_step_deg, fine_step_deg),
                                   fill=0, dtype="uint8", all_touched=False).astype(float)

    def land_fraction(shift_east_km, shift_north_km):
        """Land fraction per B04 pixel (3 x 3 sub-samples) for the coastline moved by the given shift."""
        km_per_deg_lon = 111.32 * np.cos(np.radians(volcano["lat_deg"]))
        # Image shifted east by d means image(lon) = truth(lon - d): sample the mask at lon - d.
        lat_query = lat_b04 - shift_north_km / 111.32
        lon_query = lon_b04 - shift_east_km / km_per_deg_lon
        pixel_deg = np.nanmedian(np.abs(np.diff(lat_b04, axis=0)))
        fraction = np.zeros_like(lat_b04)
        for sub_row in (-1, 0, 1):
            for sub_col in (-1, 0, 1):
                rows = np.clip(((lat_max - (lat_query + sub_row * pixel_deg / 3)) / fine_step_deg).astype(int), 0, n_rows - 1)
                cols = np.clip((((lon_query + sub_col * pixel_deg / 3) - lon_min) / fine_step_deg).astype(int), 0, n_cols - 1)
                fraction += land_fine[rows, cols]
        return fraction / 9.0

    base_fraction = land_fraction(0.0, 0.0)
    n_land = int(np.sum(clear & (base_fraction > 0.9)))
    n_sea = int(np.sum(clear & (base_fraction < 0.1)))
    if n_land < 30 or n_sea < 30:
        return result("NOT TESTABLE", f"too few clear land ({n_land}) or sea ({n_sea}) pixels", n_clear_land_px=n_land,
                      n_clear_sea_px=n_sea)
    shift_list = np.arange(-max_shift_km, max_shift_km + 1e-9, step_km)
    best = (-np.inf, 0.0, 0.0)
    for shift_east_km in shift_list:
        for shift_north_km in shift_list:
            fraction = land_fraction(shift_east_km, shift_north_km)[clear]
            if np.std(fraction) == 0:
                continue
            correlation = np.corrcoef(b04[clear], fraction)[0, 1]
            if correlation > best[0]:
                best = (correlation, shift_east_km, shift_north_km)
    correlation, offset_east_km, offset_north_km = best
    at_edge = max(abs(offset_east_km), abs(offset_north_km)) >= max_shift_km - 1e-9
    if at_edge and correlation >= MIN_CORRELATION_FOR_PASS:
        return result("FAIL?", f"best match at the search edge ({offset_east_km:+.2f} E, {offset_north_km:+.2f} N km, "
                               f"r={correlation:.2f}): possible gross crop error > {max_shift_km:g} km - look at the check figure",
                      offset_east_km=offset_east_km, offset_north_km=offset_north_km, peak_correlation=correlation,
                      n_clear_land_px=n_land, n_clear_sea_px=n_sea)
    if correlation < MIN_CORRELATION_FOR_PASS or at_edge:
        return result("INCONCLUSIVE", f"weak fit (r={correlation:.2f} < {MIN_CORRELATION_FOR_PASS}"
                                      f"{', peak at search edge' if at_edge else ''}): cloud/glint or little coast",
                      offset_east_km=offset_east_km, offset_north_km=offset_north_km, peak_correlation=correlation,
                      n_clear_land_px=n_land, n_clear_sea_px=n_sea)
    offset_km = float(np.hypot(offset_east_km, offset_north_km))
    status = "PASS" if offset_km <= GROSS_ERROR_LIMIT_KM else "FAIL"
    return result(status, f"image shifted {offset_east_km:+.2f} km east, {offset_north_km:+.2f} km north of the coastline "
                          f"(r={correlation:.2f}, {n_land} land / {n_sea} sea clear px; limit {GROSS_ERROR_LIMIT_KM} km)",
                  offset_east_km=offset_east_km, offset_north_km=offset_north_km, peak_correlation=correlation,
                  n_clear_land_px=n_land, n_clear_sea_px=n_sea)


def viewer_links(crop_path, volcano):
    """
    Links to independent viewers for a by-eye comparison (convenience only; check that the page opens at
    the right place and time). NASA Worldview shows polar-orbiter (MODIS/VIIRS) true colour of that day;
    Copernicus Browser shows Sentinel-2/Landsat around the volcano.
    """
    from netCDF4 import Dataset
    with Dataset(crop_path) as dataset:
        slot_time = dt.datetime.fromisoformat(dataset.getncattr("nominal_slot_utc"))
    lat_deg, lon_deg = volcano["lat_deg"], volcano["lon_deg"]
    links = {
        "NASA Worldview (same day, MODIS/VIIRS)": (f"https://worldview.earthdata.nasa.gov/?v={lon_deg - 0.7:.3f},{lat_deg - 0.7:.3f},"
                                                   f"{lon_deg + 0.7:.3f},{lat_deg + 0.7:.3f}&t={slot_time:%Y-%m-%d}-T{slot_time:%H:%M:%S}Z"),
        "Copernicus Browser (Sentinel-2/Landsat)": f"https://browser.dataspace.copernicus.eu/?zoom=11&lat={lat_deg:.4f}&lng={lon_deg:.4f}",
    }
    for name, url in links.items():
        print(f"  {name}: {url}")
    return links
