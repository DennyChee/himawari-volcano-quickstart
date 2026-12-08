#!/usr/bin/env python
# Usage:       from hsd_as_r21 import read_hsd_crop_as_r21, hsd_geometry_parameters
#              crop = read_hsd_crop_as_r21("HS_H09_20231203_0800_marapi.nc", ["tbb_13", "SOZ"], half_width_px=25)
#              python hsd_as_r21.py --hsd HS_...nc --r21 NC_...nc --half-width-px 25   (self-test vs R21)
# Description: Read an HSD crop (scripts/himawari/download/hsd_download_crop.py: native fixed
#              grid, bands in resolution groups) and return it in the SAME form as the old R21
#              crop reader himawari_common.read_crop(): regular 0.02 deg lat/lon grid (1-D
#              coordinates, R21 full-disk nodes), variables tbb_07..tbb_16 (K), albedo_01..06
#              (JMA albedo 0-1: NOT divided by cos(solar zenith); divide by cos(SOZ) before comparing
#              with Sentinel-2/Landsat TOA reflectance), SOZ/SOA/SAZ/SAA (deg), start_time_utc and
#              observation_time_utc. Lets the R21-era analysis scripts run unchanged on HSD.
# Date:        2026-11-23
#
# How R21 is made (reverse-engineered 2026-11-23 on same-scan pairs; 96-98 % of pixels identical):
#   - 2 km bands: fixed-grid pixel whose line/column is the node's projected line/column
#     rounded half up (ties -> south/east; matters at the equator).
#   - 0.5 / 1 km bands (B03; B01, B02, B04): first averaged onto the 2 km fixed-grid pixels
#     (mean of the 4x4 / 2x2 fine pixels in each 2 km pixel), then nearest as above.
#   - Reflectance: R21 albedo = HSD (satpy) reflectance / 100 * d^2, d = Earth-Sun distance (AU),
#     computed with JMA's NOMINAL count->radiance coefficients. satpy (our crops) uses the
#     UPDATED (vicarious) coefficients: equal for H09 so far, 2-3.4 % different for H08 B01-B04
#     (2021). vis_calibration='nominal' converts exactly using the coefficients stored in the crop.
#     satpy's ahi_hsd reader applies NO Earth-Sun correction; JMA's R21 does (physically
#     correct, normalised to 1 AU). The HSD crop files on disk are therefore UNCORRECTED.
#   - Brightness temperatures: no conversion.
# Angles (R21 provides them per pixel; HSD crops do not, so they are computed here):
#   - SOZ/SOA: pyorbital solar position at the summit scan time (one time for the crop; the
#     crop is scanned within ~30 s). Azimuth convention matched to R21 (checked in self-test).
#   - SAZ/SAA: satellite at its ACTUAL position (HSD header, orbital_parameters), ellipsoid surface
#     point, local geodetic zenith/azimuth (matches R21 to < 0.006 deg).
# Times:
#   - start_time_utc = nominal slot + 40.9 s (R21's full-disk start offset, all eras, +/-1.5 s).
#   - observation_time_utc = summit_scan_time_utc (midpoint of the summit's block-9 swath, +/-15 s);
#     R21's per-pixel 'Hour' is the swath START (r21_compatibility=True reproduces that).

import argparse
import datetime as dt
import json
import os

import numpy as np
from netCDF4 import Dataset

# R21 full-disk grid (from the R21 global attributes): upper-left node 60 N, 80 E, 0.02 deg.
R21_UPPER_LEFT_LAT_DEG = 60.0
R21_UPPER_LEFT_LON_DEG = 80.0
R21_GRID_STEP_DEG = 0.02
# Nominal geometry used by JMA (R21 geometry_parameters: Rs 42164 km, req 6378.137 km, rpol 6356.7523 km).
SATELLITE_DISTANCE_KM = 42164.0
EARTH_EQUATORIAL_RADIUS_KM = 6378.137
EARTH_POLAR_RADIUS_KM = 6356.7523
# R21 full-disk start after the nominal slot (median of 400 R21 crops 2021-2024; 2017: 41.5 s).
R21_START_OFFSET_S = 40.9

_WARNED = {}  # one-time warnings

BAND_TO_R21_NAME = {f"B{number:02d}": (f"albedo_{number:02d}" if number <= 6 else f"tbb_{number:02d}")
                    for number in range(1, 17)}
R21_NAME_TO_BAND = {r21_name: band for band, r21_name in BAND_TO_R21_NAME.items()}
ANGLE_NAMES = ("SOZ", "SOA", "SAZ", "SAA")


def r21_grid_for_summit(summit_lat_deg, summit_lon_deg, half_width_px):
    """
    1-D latitude/longitude (deg, pixel centres) of the R21 crop around a summit, exactly as the
    old cropper (crop_himawari.py) cut it from the 6001 x 6001 R21 full disk:
      - R21 stores its coordinates in float32 computed as float32(60) - i * float32(0.02)
        (and 80 + i * 0.02); this reproduces the stored values bit for bit (checked 2026-11-23);
      - the centre node is the argmin of |coordinate - summit| over those float32 values, so a
        summit exactly between two nodes (Ruang lon 125.37) resolves like the old cropper did;
      - +/- half_width_px nodes, latitude north -> south.
    """
    node_index = np.arange(6001)
    full_lat_deg = (np.float32(R21_UPPER_LEFT_LAT_DEG) - node_index.astype(np.float32) * np.float32(R21_GRID_STEP_DEG)).astype(np.float64)
    full_lon_deg = (np.float32(R21_UPPER_LEFT_LON_DEG) + node_index.astype(np.float32) * np.float32(R21_GRID_STEP_DEG)).astype(np.float64)
    centre_row = int(np.argmin(np.abs(full_lat_deg - summit_lat_deg)))
    centre_col = int(np.argmin(np.abs(full_lon_deg - summit_lon_deg)))
    rows = slice(centre_row - half_width_px, centre_row + half_width_px + 1)
    cols = slice(centre_col - half_width_px, centre_col + half_width_px + 1)
    return full_lat_deg[rows], full_lon_deg[cols]


def earth_sun_distance_au(time_utc):
    """Earth-Sun distance (AU) at a UTC time (pyorbital, the same function satpy uses)."""
    from pyorbital.astronomy import sun_earth_distance_correction
    return float(sun_earth_distance_correction(np.datetime64(time_utc)))


def _read_group(dataset, band):
    """(values, lat, lon, x_m, y_m, group_name) of one band from whichever resolution group holds it; None if absent."""
    for group_name, group in dataset.groups.items():
        if band in group.variables:
            def as_float(name):
                return np.ma.filled(group.variables[name][:].astype(np.float64), np.nan)
            return as_float(band), as_float("latitude"), as_float("longitude"), as_float("x"), as_float("y"), group_name
    return None


def _average_onto_coarse_pixels(fine_values, fine_x_m, fine_y_m, coarse_x_m, coarse_y_m):
    """
    Mean of the fine pixels (0.5 / 1 km) inside each coarse 2 km fixed-grid pixel, using the
    projection x/y coordinates (so the blocks line up with the full-disk 2 km pixels, not with
    the crop edge). Output: 2-D array on the coarse grid (NaN where no fine pixel falls).
    """
    coarse_dx = np.median(np.abs(np.diff(coarse_x_m)))
    coarse_dy = np.median(np.abs(np.diff(coarse_y_m)))
    # Index of the coarse pixel containing each fine pixel centre (x increases with column,
    # y decreases with row in this crop; searchsorted on sorted edges handles either order).
    col_index = np.rint((fine_x_m - coarse_x_m[0]) / (coarse_x_m[1] - coarse_x_m[0])).astype(int)
    row_index = np.rint((fine_y_m - coarse_y_m[0]) / (coarse_y_m[1] - coarse_y_m[0])).astype(int)
    col_grid, row_grid = np.meshgrid(col_index, row_index)
    inside = ((col_grid >= 0) & (col_grid < len(coarse_x_m)) & (row_grid >= 0) & (row_grid < len(coarse_y_m))
              & np.isfinite(fine_values))
    sums = np.zeros((len(coarse_y_m), len(coarse_x_m)))
    counts = np.zeros_like(sums)
    np.add.at(sums, (row_grid[inside], col_grid[inside]), fine_values[inside])
    np.add.at(counts, (row_grid[inside], col_grid[inside]), 1)
    # Only fully covered coarse pixels (all 4x4 or 2x2 fine pixels present), like a true block mean.
    n_expected = int(round(coarse_dx / np.median(np.abs(np.diff(fine_x_m))))) * \
        int(round(coarse_dy / np.median(np.abs(np.diff(fine_y_m)))))
    return np.where(counts >= n_expected, sums / np.maximum(counts, 1), np.nan)


def _fixed_grid_index_map(group, band, target_lat_deg, target_lon_deg):
    """
    For each target 0.02 deg node, the (row, col) of the 2 km fixed-grid pixel that JMA's R21
    resampling takes: the node is projected into the crop's geostationary projection (pyproj,
    CF grid mapping of the crop) and its fractional line/column is rounded HALF UP (ties go to
    the larger line/column number, i.e. south/east: at the equator, which lies exactly between
    two scan lines, R21 takes the southern line - verified 2026-11-23, Marapi row at 0.00 N).
    Output: (row_index, col_index, inside_crop) 2-D arrays on the target grid.
    """
    import pyproj
    grid_mapping = group.variables[group.variables[band].getncattr("grid_mapping")]
    projection = pyproj.CRS.from_cf({name: grid_mapping.getncattr(name) for name in grid_mapping.ncattrs()})
    to_projection = pyproj.Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    x_m = np.asarray(group.variables["x"][:], dtype=np.float64)
    y_m = np.asarray(group.variables["y"][:], dtype=np.float64)
    target_lon_grid, target_lat_grid = np.meshgrid(target_lon_deg, target_lat_deg)
    target_x_m, target_y_m = to_projection.transform(target_lon_grid, target_lat_grid)
    fractional_col = (target_x_m - x_m[0]) / (x_m[1] - x_m[0])
    fractional_row = (target_y_m - y_m[0]) / (y_m[1] - y_m[0])
    # +1e-6 makes exact ties (0.5) round up despite float noise in the projected coordinates.
    col_index = np.floor(fractional_col + 0.5 + 1e-6).astype(int)
    row_index = np.floor(fractional_row + 0.5 + 1e-6).astype(int)
    inside_crop = (col_index >= 0) & (col_index < len(x_m)) & (row_index >= 0) & (row_index < len(y_m))
    return np.clip(row_index, 0, len(y_m) - 1), np.clip(col_index, 0, len(x_m) - 1), inside_crop


def _satellite_angles_deg(latitude_deg, longitude_deg, satellite_lat_deg, satellite_lon_deg, satellite_distance_km):
    """
    Satellite zenith and azimuth (deg) at surface points (2-D lat/lon grids) for a satellite at
    (satellite_lat_deg, satellite_lon_deg, geocentric distance satellite_distance_km). Geodetic local
    vertical on the ellipsoid; azimuth clockwise from north. With the ACTUAL satellite position from
    the HSD header (orbital_parameters) this matches R21 SAZ to < 0.006 deg (nominal 140.7 E: 0.03-0.10 deg).
    """
    lat_rad = np.radians(latitude_deg)
    lon_rad = np.radians(longitude_deg)
    eccentricity_sq = 1 - (EARTH_POLAR_RADIUS_KM / EARTH_EQUATORIAL_RADIUS_KM) ** 2
    prime_vertical_km = EARTH_EQUATORIAL_RADIUS_KM / np.sqrt(1 - eccentricity_sq * np.sin(lat_rad) ** 2)
    # Earth-centred Cartesian position of the surface point and of the satellite.
    point_xyz = np.stack([prime_vertical_km * np.cos(lat_rad) * np.cos(lon_rad),
                          prime_vertical_km * np.cos(lat_rad) * np.sin(lon_rad),
                          prime_vertical_km * (1 - eccentricity_sq) * np.sin(lat_rad)], axis=-1)
    sat_lat_rad, sat_lon_rad = np.radians(satellite_lat_deg), np.radians(satellite_lon_deg)
    satellite_xyz = satellite_distance_km * np.array([np.cos(sat_lat_rad) * np.cos(sat_lon_rad),
                                                      np.cos(sat_lat_rad) * np.sin(sat_lon_rad), np.sin(sat_lat_rad)])
    look = satellite_xyz - point_xyz
    look /= np.linalg.norm(look, axis=-1, keepdims=True)
    # Local east-north-up unit vectors (geodetic).
    east = np.stack([-np.sin(lon_rad), np.cos(lon_rad), np.zeros_like(lon_rad)], axis=-1)
    north = np.stack([-np.sin(lat_rad) * np.cos(lon_rad), -np.sin(lat_rad) * np.sin(lon_rad), np.cos(lat_rad)], axis=-1)
    up = np.stack([np.cos(lat_rad) * np.cos(lon_rad), np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)], axis=-1)
    zenith_deg = np.degrees(np.arccos(np.clip(np.sum(look * up, axis=-1), -1, 1)))
    azimuth_deg = np.degrees(np.arctan2(np.sum(look * east, axis=-1), np.sum(look * north, axis=-1)))
    return zenith_deg, azimuth_deg


def _actual_satellite_position(group, band):
    """(lat deg, lon deg, geocentric distance km) of the satellite from the band's orbital_parameters
    (satpy: altitude above the equatorial radius); falls back to the nominal position."""
    try:
        orbit = json.loads(group.variables[band].getncattr("orbital_parameters"))
        return (float(orbit["satellite_actual_latitude"]), float(orbit["satellite_actual_longitude"]),
                float(orbit["satellite_actual_altitude"]) / 1000.0 + EARTH_EQUATORIAL_RADIUS_KM)
    except (AttributeError, KeyError, ValueError):
        if not _WARNED.get("satellite_position"):
            print("  WARNING: HSD crop has no orbital_parameters; satellite angles use the nominal "
                  "sub-satellite point (SAZ error ~0.03-0.1 deg)")
            _WARNED["satellite_position"] = True
        return 0.0, _sub_satellite_lon_deg(group, band), SATELLITE_DISTANCE_KM


def _solar_angles_deg(time_utc, latitude_deg, longitude_deg):
    """Solar zenith and azimuth (deg, azimuth clockwise from north, -180..180) via pyorbital."""
    from pyorbital.astronomy import get_alt_az
    altitude_rad, azimuth_rad = get_alt_az(np.datetime64(time_utc), longitude_deg, latitude_deg)
    azimuth_deg = np.degrees(azimuth_rad)
    azimuth_deg = np.where(azimuth_deg > 180, azimuth_deg - 360, azimuth_deg)
    return 90.0 - np.degrees(altitude_rad), azimuth_deg


def _updated_to_nominal_reflectance(reflectance_percent, band, attributes):
    """
    Convert satpy 'update'-mode reflectance (%) to nominal-coefficient reflectance (%), exactly:
    reflectance = 100 c' (gain * count + offset)  =>  count = (R_upd / (100 c') - o_upd) / g_upd,
    R_nom = 100 c' (g_nom * count + o_nom). satpy falls back to nominal when the updated pair is
    (0, 0), in which case nothing changes. Linear, so it commutes with the 2 km block average.
    """
    if "vis_calibration_coefficients" not in attributes:
        raise KeyError("HSD crop has no vis_calibration_coefficients attribute (made before 2026-11-23); "
                       "re-download it to use vis_calibration='nominal'")
    coefficients = json.loads(attributes["vis_calibration_coefficients"])[band]
    if coefficients["gain_updated"] == 0 and coefficients["offset_updated"] == 0:
        return reflectance_percent
    albedo_factor = 100.0 * coefficients["rad2albedo"]
    count = (reflectance_percent / albedo_factor - coefficients["offset_updated"]) / coefficients["gain_updated"]
    nominal_percent = albedo_factor * (coefficients["gain_nominal"] * count + coefficients["offset_nominal"])
    # satpy clips reflectance at 0, so an exact 0 is "<= 0" and cannot be inverted: keep it 0
    # (very dark pixels only; block means of clipped values are slightly high there).
    return np.where(reflectance_percent == 0, 0.0, np.clip(nominal_percent, 0, None))


def _summit_observation_time(attributes, r21_compatibility):
    """
    Summit scan time: swath midpoint (default, +/-15 s) or swath start (R21 'Hour' convention).
    Raises KeyError if the crop has no block-9 scan time (crops made before 2026-11-19, or a summit
    outside the downloaded segments): falling back to the slot time would shift the solar angles by
    up to ~1 deg (the summit is scanned up to ~6.5 min after the nominal slot).
    """
    key = "summit_scan_swath_start_utc" if r21_compatibility else "summit_scan_time_utc"
    if key not in attributes:
        raise KeyError(f"HSD crop has no {key} attribute (no summit scan time); re-download it with the current downloader")
    return _parse_time(attributes[key])


def _full_disk_start_time(attributes):
    """
    Full-disk observation start (R21 'start_time' equivalent) = nominal slot + R21_START_OFFSET_S.
    R21's start_time is ~41 s after the nominal slot in every era (2017: 41.5 s; 2021-2024
    median 40.9 s, p5-p95 40.2-41.7 s over 400 crops); satpy's observation_start_time is not the
    same quantity (segment files: start of the first downloaded segment; 2017 files: 21 s).
    """
    return _parse_time(attributes["nominal_slot_utc"]) + dt.timedelta(seconds=R21_START_OFFSET_S)


def _parse_time(text):
    """'YYYY-MM-DD HH:MM:SS[.ffffff]' or ISO 'YYYY-MM-DDTHH:MM:SS' -> datetime."""
    return dt.datetime.fromisoformat(text.replace(" ", "T"))


def read_hsd_crop_as_r21(crop_file, variable_names=None, half_width_px=25, vis_calibration="updated",
                         summit_lat_deg=None, summit_lon_deg=None, r21_compatibility=False):
    """
    Load an HSD crop in the same form as the R21 himawari_common.read_crop().

    Inputs:  crop_file - HSD crop NetCDF (HS_<sat>_<YYYYMMDD>_<HHMM>_<volcano>.nc)
             variable_names - R21 names to return (tbb_XX, albedo_XX, SOZ/SOA/SAZ/SAA);
                              default: every band in the crop + the four angles
             half_width_px - R21 crop half width in 0.02 deg nodes (config CROP_HALF_WIDTH_PX)
             summit_lat_deg, summit_lon_deg - centre of the R21-equivalent grid (the old R21 config's
                               SUMMIT_*); default: the summit stored in the HSD crop
             r21_compatibility - for identity TESTS only (default False): observation_time_utc = START of
                               the summit's scan swath (what R21's per-pixel 'Hour' holds; default is
                               the swath midpoint, the better estimate of the true time) and every value
                               rounded to R21's int16 storage step (tbb 0.01 K + 273.15, albedo 1e-4,
                               angles 0.01 deg) and decoded with R21's formula.
             vis_calibration - 'updated' (default: JMA updated/vicarious VIS coefficients, as in the
                               HSD crop; recommended for analysis) or 'nominal' (JMA nominal
                               coefficients = what R21 uses; for R21-identity tests). Needs the
                               crop attribute vis_calibration_coefficients (crops from 2026-11-23 on).
    Output:  dict with 'latitude_deg', 'longitude_deg' (1-D), 'start_time_utc',
             'observation_time_utc', 'attributes' (HSD global attributes + 'crop_source'='hsd'),
             and one 2-D float64 array per requested variable (NaN outside the HSD crop).
             A requested band that is not in the crop (e.g. albedo_03 in a night crop) raises
             KeyError. NOTE: unlike R21 (always all 16 bands, NaN at night), HSD night crops only
             hold B05-B16, and variable_names=None returns only the bands present.
             Pre-2020 crops: B01/B02/B04 come from JMA's 2 km (R20) files and are used as they are
             (no own 2x2 average); equivalence with R21 for that era is not yet verified.
    """
    if not os.path.exists(crop_file):
        raise FileNotFoundError(f"HSD crop not found: {crop_file}")
    with Dataset(crop_file, "r") as dataset:
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
        bands_in_crop = attributes["bands"].split(",")
        if "data_gap" in attributes and not _WARNED.get("data_gap"):
            print(f"  WARNING: {os.path.basename(crop_file)} is a marked data gap ({attributes['data_gap']}); "
                  f"its bands are all NaN (further gap crops not reported)")
            _WARNED["data_gap"] = True
        if variable_names is None:
            variable_names = [BAND_TO_R21_NAME[band] for band in bands_in_crop] + list(ANGLE_NAMES)
        if summit_lat_deg is None or summit_lon_deg is None:
            summit_lat_deg = float(attributes["summit_lat_deg"])
            summit_lon_deg = float(attributes["summit_lon_deg"])
        latitude_deg, longitude_deg = r21_grid_for_summit(summit_lat_deg, summit_lon_deg, half_width_px)

        # --- The 2 km group defines the nearest-neighbour map for every band ---
        reference = _read_group(dataset, "B13") or _read_group(dataset, "B07")
        if reference is None:
            raise KeyError(f"HSD crop {os.path.basename(crop_file)} has neither B13 nor B07 (needed for the 2 km grid)")
        _, lat_2km, lon_2km, x_2km, y_2km, group_2km = reference
        group_2km_vars = dataset.groups[group_2km].variables
        reference_band = "B13" if "B13" in group_2km_vars else "B07"
        row_index, col_index, inside_crop = _fixed_grid_index_map(dataset.groups[group_2km], reference_band,
                                                                  latitude_deg, longitude_deg)
        sub_lon_deg = _sub_satellite_lon_deg(dataset.groups[group_2km], reference_band)
        satellite_position = _actual_satellite_position(dataset.groups[group_2km], reference_band)

        crop = {"latitude_deg": latitude_deg, "longitude_deg": longitude_deg,
                "start_time_utc": _full_disk_start_time(attributes),
                "observation_time_utc": _summit_observation_time(attributes, r21_compatibility),
                "attributes": dict(attributes, crop_source="hsd", hsd_file=os.path.basename(crop_file),
                                   sub_lon_deg=sub_lon_deg)}
        d_squared = earth_sun_distance_au(crop["observation_time_utc"] or crop["start_time_utc"]) ** 2

        for variable_name in variable_names:
            if variable_name in ANGLE_NAMES:
                continue
            band = R21_NAME_TO_BAND.get(variable_name)
            if band is None:
                raise KeyError(f"{variable_name}: not an R21 band or angle name")
            band_data = _read_group(dataset, band)
            if band_data is None:
                raise KeyError(f"{variable_name} ({band}) not in HSD crop {os.path.basename(crop_file)} "
                               f"(bands: {attributes['bands']})")
            values, _, _, x_m, y_m, group_name = band_data
            if group_name != group_2km:
                # 0.5 / 1 km band: block-average onto the 2 km fixed-grid pixels first (as JMA does for R21).
                values = _average_onto_coarse_pixels(values, x_m, y_m, x_2km, y_2km)
            regridded = values[row_index, col_index]
            regridded = np.where(inside_crop, regridded, np.nan)
            if variable_name.startswith("albedo_"):
                if vis_calibration == "nominal":
                    regridded = _updated_to_nominal_reflectance(regridded, band, attributes)
                elif vis_calibration != "updated":
                    raise ValueError(f"vis_calibration must be 'updated' or 'nominal', got {vis_calibration!r}")
                # HSD reflectance (%) without Earth-Sun correction -> R21 albedo (0-1), normalised to 1 AU
                # (still not divided by cos(SOZ), as in R21).
                regridded = regridded / 100.0 * d_squared
            crop[variable_name] = regridded

    # --- Angles on the 0.02 deg grid ---
    requested_angles = [name for name in variable_names if name in ANGLE_NAMES]
    if requested_angles:
        lon_grid, lat_grid = np.meshgrid(longitude_deg, latitude_deg)
        angle_time = crop["observation_time_utc"] or crop["start_time_utc"]
        if {"SOZ", "SOA"} & set(requested_angles):
            crop["SOZ"], crop["SOA"] = _solar_angles_deg(angle_time, lat_grid, lon_grid)
        if {"SAZ", "SAA"} & set(requested_angles):
            crop["SAZ"], crop["SAA"] = _satellite_angles_deg(lat_grid, lon_grid, *satellite_position)
        for name in ANGLE_NAMES:
            if name not in requested_angles:
                crop.pop(name, None)
    if r21_compatibility:
        for name in [key for key in crop if key.startswith(("tbb_", "albedo_")) or key in ANGLE_NAMES]:
            crop[name] = _quantize_like_r21(name, crop[name])
    return crop


# R21 int16 packing (identical in every R21 file checked, H08 2017 and H09 2023): (scale, offset),
# stored as float32 attributes; using the float32 values makes the decoded float64 bit-identical.
R21_PACKING = {"tbb": (np.float32(0.01), np.float32(273.15)), "albedo": (np.float32(1e-4), np.float32(0.0)),
               "angle": (np.float32(0.01), np.float32(0.0))}


def _quantize_like_r21(name, values):
    """Pack to R21's int16 step and decode as himawari_common.read_scaled_variable does (NaN kept)."""
    kind = "tbb" if name.startswith("tbb_") else "albedo" if name.startswith("albedo_") else "angle"
    scale, offset = R21_PACKING[kind]
    packed = np.round((values - offset) / scale)
    return np.where(np.isfinite(values), packed.astype(np.float64) * scale + offset, np.nan)


def _sub_satellite_lon_deg(group, band):
    """Projection origin longitude (deg) from the band's CF grid-mapping variable (its name varies: FLDK, fill)."""
    grid_mapping_name = group.variables[band].getncattr("grid_mapping")
    return float(group.variables[grid_mapping_name].getncattr("longitude_of_projection_origin"))


def hsd_geometry_parameters(crop_file):
    """
    The R21 'geometry_parameters' entries the analysis scripts use, for an HSD crop:
    array with [0] sub_lon (deg), [5] Rs (km), [6] req (km); other entries NaN.
    """
    with Dataset(crop_file, "r") as dataset:
        group = next(group for group in dataset.groups.values() if "B13" in group.variables)
        sub_lon_deg = _sub_satellite_lon_deg(group, "B13")
    geometry = np.full(17, np.nan)
    geometry[0], geometry[5], geometry[6] = sub_lon_deg, SATELLITE_DISTANCE_KM, EARTH_EQUATORIAL_RADIUS_KM
    return geometry


def main():
    """Self-test: compare one HSD crop read as R21 with the real R21 crop of the same scan."""
    parser = argparse.ArgumentParser(description="Compare an HSD crop read as R21 with the real R21 crop.")
    parser.add_argument("--hsd", required=True, help="HSD crop NetCDF")
    parser.add_argument("--r21", required=True, help="R21 crop NetCDF of the same scan")
    parser.add_argument("--half-width-px", type=int, default=25, help="R21 crop half width (nodes)")
    parser.add_argument("--vis-calibration", default="nominal", choices=["nominal", "updated"],
                        help="nominal reproduces R21 (default for this self-test)")
    arguments = parser.parse_args()
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "merapi"))
    import himawari_common as hc  # R21 reader (Merapi copy)

    print(f"[1/2] Reading {os.path.basename(arguments.hsd)} as R21 and {os.path.basename(arguments.r21)}...")
    r21 = hc.read_crop(arguments.r21)
    hsd = read_hsd_crop_as_r21(arguments.hsd, half_width_px=arguments.half_width_px,
                               vis_calibration=arguments.vis_calibration)
    print(f"  grids identical: lat {np.allclose(hsd['latitude_deg'], r21['latitude_deg'], atol=1e-4)}, "
          f"lon {np.allclose(hsd['longitude_deg'], r21['longitude_deg'], atol=1e-4)}")
    print(f"  start_time R21 {r21['start_time_utc']}  HSD {hsd['start_time_utc']}")
    print(f"  observation_time R21 {r21.get('observation_time_utc')}  HSD {hsd['observation_time_utc']}")
    print("[2/2] Per-variable differences (HSD-as-R21 minus R21; albedo in reflectance %-points):")
    for name in sorted(key for key in hsd if key.startswith(("tbb_", "albedo_")) or key in ANGLE_NAMES):
        if name not in r21:
            continue
        difference = hsd[name] - r21[name]
        if name.endswith(("SOA", "SAA")):
            difference = (difference + 180) % 360 - 180  # wrap azimuths
        if name.startswith("albedo_"):
            difference = difference * 100
        finite = np.isfinite(difference)
        tolerance = 0.01 if name.startswith("albedo_") else 0.011
        print(f"  {name:10s} n={finite.sum():5d}  bias {np.nanmean(difference):+8.3f}  rms {np.sqrt(np.nanmean(difference ** 2)):7.3f}  "
              f"max|d| {np.nanmax(np.abs(difference)):7.2f}  identical {np.mean(np.abs(difference[finite]) < tolerance):5.0%}  "
              f"NaN-only-in-HSD {int((~np.isfinite(hsd[name]) & np.isfinite(r21[name])).sum())}")
    print("Done.")


if __name__ == "__main__":
    main()
