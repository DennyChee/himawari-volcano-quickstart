#!/usr/bin/env python
# Usage:       python hsd_download_crop.py --config ../../../config/himawari/hsd_download.cfg \
#                  --slots 2024-04-16T14:00,2023-12-03T08:00 --run-name _test
#              python hsd_download_crop.py --config ../../../config/himawari/hsd_download.cfg \
#                  --slot-csv geo_slots.csv --run-name full   (slot CSV from scripts/common/events.py)
# Description: For each Himawari time slot: download the HSD full-disk segments that hold
#              the volcanoes (default 4-6) from the public NOAA AWS bucket, read them with
#              satpy (ahi_hsd), crop EVERY catalogue volcano at native band resolution
#              (0.5 / 1 / 2 km kept in separate NetCDF groups), verify the crops, then delete
#              the raw segments. Resumable: a slot whose 8 crops all exist is skipped.
#              Slots before 2020-01-01 exist on AWS only as one full-disk file per band
#              (S0101); those are fetched whole, with B01/B02/B04 at 2 km (see
#              PRE2020_BAND_RESOLUTION_CODE). Updated 2026-11-23.
#              One TSV line per slot goes to <DATA_ROOT>/<run>/logs/slot_status[_<worker>].tsv.
#              Each crop's global attributes hold the summit scan-time window (HSD block 9).
# Date:        2026-11-19
#
# Scientific notes:
#   - Calibration: B01-B06 -> reflectance (%), B07-B16 -> brightness temperature (K), using
#     satpy's ahi_hsd defaults (JMA calibration coefficients in the file headers).
#   - Geolocation: satpy's fixed-grid (geos) navigation, i.e. lat/lon of the ellipsoid
#     surface. NO parallax correction: elevated summits and plumes appear displaced away
#     from the sub-satellite point (140.7 E for H08/H09). Correct later, not here.
#   - Times: the slot tag is the nominal scan start; each crop's global attributes hold the
#     summit's scan-swath window from HSD header block 9 (summit_scan_time_utc, +/-15 s).
#   - Band set depends on the slot time only: B05-B16 when the sun is down (SZA > 95 deg) at
#     ALL summits, otherwise all 16 bands (attribute band_set / bands in each crop).
#   - Completion: crops are written as .part, verified for all volcanoes, then renamed, so an
#     existing crop file always means a verified crop. Slots with data absent on the server
#     are listed in logs/no_data_slots*.txt and not retried.

import argparse
import csv
import datetime as dt
import glob
import json
import logging
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

# Shared event/slot logic lives in scripts/common (one rule set for all sensors).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import events  # noqa: E402

# HSD resolution code per band: 0.5 km for B03, 1 km for B01/B02/B04, 2 km otherwise.
BAND_RESOLUTION_CODE = {"B01": "R10", "B02": "R10", "B03": "R05", "B04": "R10"}
# NOAA H08 archive before this date holds ONE full-disk file per band (..._S0101.DAT.bz2),
# not 10 segments (checked on AWS 2026-11-23: 2019-12-31 = S0101, 2020-01-01 = Sxx10).
SEGMENTED_ARCHIVE_START = dt.datetime(2020, 1, 1)
# Pre-2020 full-disk files are large (B03 0.5 km ~325 MB, B01/02/04 1 km ~85 MB each), and
# the old archive also has 2 km (R20) copies of B01-B04. Decision 2026-11-23 (DC): keep
# B03 at native 0.5 km (plume height / vent offset), take B01/B02/B04 at 2 km (quicklooks,
# cloud masking). Post-2020 crops keep native 1 km for B01/B02/B04.
PRE2020_BAND_RESOLUTION_CODE = {"B01": "R20", "B02": "R20", "B03": "R05", "B04": "R20"}
# Group name in the crop NetCDF per resolution (satpy's CF writer needs one area per group).
RESOLUTION_GROUP = {"R05": "res_0p5km", "R10": "res_1km", "R20": "res_2km"}
# JMA housekeeping: no full-disk observation at these nominal times (checked on AWS 2026-11-19).
HOUSEKEEPING_HHMM = ("0240", "1440")
# Drop B01-B04 only if the sun is this far below the horizon at every summit (deg).
NIGHT_ONLY_MIN_SOLAR_ZENITH_DEG = 95.0


def read_config(config_path):
    """
    Parse a KEY=VALUE config file ('#' comments) into a dict of strings. Matching quotes
    around a value are stripped (bash would strip them too); a line without '=' is an error.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    config = {}
    with open(config_path) as config_file:
        for line_number, raw_line in enumerate(config_file, start=1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"{config_path}:{line_number}: expected KEY=VALUE, got '{line}'")
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            config[key.strip()] = value
    return config


def is_full_disk_archive(slot_time):
    """True if the NOAA archive stores this slot as one full-disk file per band (before 2020)."""
    return slot_time < SEGMENTED_ARCHIVE_START


def resolution_code_for(band, slot_time):
    """HSD resolution code ('R05', 'R10', 'R20') fetched for this band at this slot's archive era."""
    code_table = PRE2020_BAND_RESOLUTION_CODE if is_full_disk_archive(slot_time) else BAND_RESOLUTION_CODE
    return code_table.get(band, "R20")


def hsd_keys_for_slot(slot_time, satellite, band_list, segment_list, bucket_prefix):
    """
    Build the S3 object keys of the HSD files for one slot.

    Inputs:  slot_time (datetime, nominal UTC), satellite 'H08'/'H09', band_list ['B01',...],
             segment_list [4, 5, 6], bucket_prefix 'AHI-L1b-FLDK'
    Output:  list of keys like AHI-L1b-FLDK/2024/04/16/1400/HS_H09_20240416_1400_B07_FLDK_R20_S0510.DAT.bz2
             Before 2020: one full-disk key per band, e.g. ..._B03_FLDK_R05_S0101.DAT.bz2
             (segment_list is ignored for those slots).
    """
    date_tag = slot_time.strftime("%Y%m%d")
    hhmm_tag = slot_time.strftime("%H%M")
    folder = f"{bucket_prefix}/{slot_time:%Y/%m/%d}/{hhmm_tag}"
    key_list = []
    for band in band_list:
        resolution_code = resolution_code_for(band, slot_time)
        if is_full_disk_archive(slot_time):
            # Old layout: segment 1 of 1 = the whole disk in one file.
            key_list.append(f"{folder}/HS_{satellite}_{date_tag}_{hhmm_tag}_{band}_FLDK_{resolution_code}_S0101.DAT.bz2")
            continue
        for segment in segment_list:
            key_list.append(f"{folder}/HS_{satellite}_{date_tag}_{hhmm_tag}_{band}_FLDK_{resolution_code}_S{segment:02d}10.DAT.bz2")
    return key_list


def download_one(session, url, local_path, attempts, retry_wait_s):
    """
    Download one file with retries; verify size against Content-Length.

    Output: (status, n_bytes) with status 'OK', 'NOT_ON_SERVER' (HTTP 404) or 'FAILED: <reason>'.
    A file already at local_path is complete (it is only renamed from .part after the size
    check), so it is not downloaded again when a failed slot is retried.
    """
    if os.path.isfile(local_path):
        return "OK", 0
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            with session.get(url, stream=True, timeout=(30, 300)) as response:
                if response.status_code == 404:
                    return "NOT_ON_SERVER", 0
                response.raise_for_status()
                expected_bytes = int(response.headers.get("Content-Length", -1))
                partial_path = local_path + ".part"
                with open(partial_path, "wb") as out_file:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        out_file.write(chunk)
                written_bytes = os.path.getsize(partial_path)
                if expected_bytes >= 0 and written_bytes != expected_bytes:
                    raise IOError(f"size {written_bytes} != Content-Length {expected_bytes}")
                os.replace(partial_path, local_path)
                return "OK", written_bytes
        except (requests.RequestException, IOError) as error:
            last_error = str(error)[:200]
            if attempt < attempts:
                time.sleep(retry_wait_s)
    return f"FAILED: {last_error}", 0


def decompress_bz2_files(bz2_path_list, n_threads):
    """
    Decompress .DAT.bz2 files to .DAT next to them, in parallel threads (CPython's bz2
    releases the GIL, so threads use several cores). satpy would otherwise decompress them
    one by one on a single core (~32 s per all-band slot, profiled 2026-11-19).

    Inputs:  bz2_path_list (paths), n_threads (int)
    Output:  list of .DAT paths in the same order
    """
    import bz2

    def decompress_one(bz2_path):
        dat_path = bz2_path[:-4]
        # A corrupt/truncated .bz2 raises OSError/EOFError here; process_slot logs it as EXCEPTION.
        with bz2.open(bz2_path) as source_file, open(dat_path + ".part", "wb") as target_file:
            while True:
                block = source_file.read(16 << 20)
                if not block:
                    break
                target_file.write(block)
        os.replace(dat_path + ".part", dat_path)
        return dat_path

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        return list(executor.map(decompress_one, bz2_path_list))


# HSD header block 3 (projection) and block 9 (observation times), JMA HSD format
# (same layout as satpy.readers.ahi_hsd; little-endian, packed).
_HSD_PROJECTION_DTYPE = np.dtype([("hblock_number", "u1"), ("blocklength", "<u2"), ("sub_lon", "<f8"),
                                  ("CFAC", "<u4"), ("LFAC", "<u4"), ("COFF", "<f4"), ("LOFF", "<f4"),
                                  ("distance_from_earth_center", "<f8"), ("earth_equatorial_radius", "<f8"),
                                  ("earth_polar_radius", "<f8")])
_HSD_LINE_TIME_DTYPE = np.dtype([("line_number", "<u2"), ("observation_time_mjd", "<f8")])
_MJD_EPOCH = dt.datetime(1858, 11, 17)


def read_hsd_projection_and_line_times(dat_path):
    """
    Read projection constants (block 3) and the line -> observation time table (block 9)
    from one decompressed HSD segment file, walking the header blocks by their lengths.

    Output: (projection: numpy record with sub_lon, CFAC, LFAC, COFF, LOFF, distances in km,
             line_numbers: int array (full-disk line numbers of this band),
             observation_mjd: float array (Modified Julian Date, UTC))
    """
    projection = None
    with open(dat_path, "rb") as hsd_file:
        block_start = 0
        for expected_block in range(1, 10):
            hsd_file.seek(block_start)
            block_number, block_length = np.frombuffer(hsd_file.read(3), dtype=np.dtype([("n", "u1"), ("len", "<u2")]))[0]
            if block_number != expected_block:
                raise ValueError(f"{dat_path}: header block {expected_block} expected, found {block_number}")
            if block_number == 3:
                hsd_file.seek(block_start)
                projection = np.frombuffer(hsd_file.read(_HSD_PROJECTION_DTYPE.itemsize), dtype=_HSD_PROJECTION_DTYPE)[0]
            if block_number == 9:
                n_times = int(np.frombuffer(hsd_file.read(2), dtype="<u2")[0])
                table = np.frombuffer(hsd_file.read(n_times * _HSD_LINE_TIME_DTYPE.itemsize), dtype=_HSD_LINE_TIME_DTYPE)
                return projection, table["line_number"].astype(int), table["observation_time_mjd"].astype(float)
            if int(block_length) <= 0:
                raise ValueError(f"{dat_path}: corrupt header, block {block_number} has length {block_length}")
            block_start += int(block_length)
    raise ValueError(f"{dat_path}: block 9 not found")


# HSD header block 5 (calibration), JMA HSD format: common part + visible/NIR part (bands 1-6).
_HSD_CALIBRATION_DTYPE = np.dtype([("hblock_number", "u1"), ("blocklength", "<u2"), ("band_number", "<u2"),
                                   ("central_wave_length_um", "<f8"), ("valid_bits", "<u2"),
                                   ("count_error_pixels", "<u2"), ("count_outside_scan", "<u2"),
                                   ("gain_nominal", "<f8"), ("offset_nominal", "<f8")])
_HSD_VIS_CALIBRATION_DTYPE = np.dtype([("rad2albedo", "<f8"), ("update_time_mjd", "<f8"),
                                       ("gain_updated", "<f8"), ("offset_updated", "<f8")])


def read_vis_calibration_coefficients(dat_file_list, band_list):
    """
    Count -> radiance coefficients of the visible/NIR bands (B01-B06) from HSD header block 5:
    nominal (gain, offset), JMA-updated (vicarious) (gain, offset) and the radiance -> albedo
    factor c'. satpy (calib_mode='update', our default) uses the UPDATED pair when it is
    non-zero; JMA's R21 NetCDF uses the NOMINAL pair. Storing both lets the crops be converted
    exactly between the two: reflectance = 100 * c' * (gain * count + offset).

    Output: dict {band: {"gain_nominal", "offset_nominal", "gain_updated", "offset_updated",
                         "rad2albedo", "update_time_mjd"}} for the B01-B06 bands present.
    """
    coefficients = {}
    for band in band_list:
        if band not in ("B01", "B02", "B03", "B04", "B05", "B06"):
            continue
        band_files = sorted(path for path in dat_file_list if f"_{band}_" in os.path.basename(path))
        if not band_files:
            continue
        with open(band_files[0], "rb") as hsd_file:
            block_start = 0
            for expected_block in range(1, 6):
                hsd_file.seek(block_start)
                block_number, block_length = np.frombuffer(hsd_file.read(3), dtype=np.dtype([("n", "u1"), ("len", "<u2")]))[0]
                if block_number != expected_block:
                    raise ValueError(f"{band_files[0]}: header block {expected_block} expected, found {block_number}")
                if block_number == 5:
                    hsd_file.seek(block_start)
                    common = np.frombuffer(hsd_file.read(_HSD_CALIBRATION_DTYPE.itemsize), dtype=_HSD_CALIBRATION_DTYPE)[0]
                    visible = np.frombuffer(hsd_file.read(_HSD_VIS_CALIBRATION_DTYPE.itemsize), dtype=_HSD_VIS_CALIBRATION_DTYPE)[0]
                    if int(common["band_number"]) != int(band[1:]):
                        raise ValueError(f"{band_files[0]}: block 5 band_number {int(common['band_number'])} != {band}")
                    coefficients[band] = {"gain_nominal": float(common["gain_nominal"]),
                                          "offset_nominal": float(common["offset_nominal"]),
                                          "gain_updated": float(visible["gain_updated"]),
                                          "offset_updated": float(visible["offset_updated"]),
                                          "rad2albedo": float(visible["rad2albedo"]),
                                          "update_time_mjd": float(visible["update_time_mjd"])}
                    break
                block_start += int(block_length)
    return coefficients


def full_disk_line_of(lat_deg, lon_deg, projection):
    """
    Fractional full-disk image line of a surface point (height 0), CGMS LRIT/HRIT normalised
    geostationary projection (Global Specification 4.4), using the file's own constants.
    """
    polar_km = projection["earth_polar_radius"]
    equatorial_km = projection["earth_equatorial_radius"]
    satellite_distance_km = projection["distance_from_earth_center"]
    geocentric_lat_rad = np.arctan((polar_km ** 2 / equatorial_km ** 2) * np.tan(np.radians(lat_deg)))
    eccentricity_sq = 1 - polar_km ** 2 / equatorial_km ** 2
    local_radius_km = polar_km / np.sqrt(1 - eccentricity_sq * np.cos(geocentric_lat_rad) ** 2)
    delta_lon_rad = np.radians(lon_deg - projection["sub_lon"])
    # CGMS vector from satellite to the surface point (r1 toward Earth centre, r2 east-west, r3 north-south).
    vector_r1_km = satellite_distance_km - local_radius_km * np.cos(geocentric_lat_rad) * np.cos(delta_lon_rad)
    vector_r2_km = -local_radius_km * np.cos(geocentric_lat_rad) * np.sin(delta_lon_rad)
    vector_r3_km = local_radius_km * np.sin(geocentric_lat_rad)
    y_scan_deg = np.degrees(np.arcsin(-vector_r3_km / np.sqrt(vector_r1_km ** 2 + vector_r2_km ** 2 + vector_r3_km ** 2)))
    return projection["LOFF"] + y_scan_deg * projection["LFAC"] / 2 ** 16


def mjd_to_datetime(mjd):
    """Modified Julian Date (days, UTC) -> datetime."""
    return _MJD_EPOCH + dt.timedelta(days=float(mjd))


def summit_scan_times(dat_file_list, volcano_table, band="B13"):
    """
    Scan time window (UTC) of each volcano's summit line in one band.

    Block 9 lists the START time of each scan swath (~240 lines at 2 km, ~29 s), keyed by the
    swath's first line; each segment also repeats its last time at its final line. Within a
    swath AHI scans east-west, so the summit time is only known to lie inside its swath:
    we return the swath start, the swath end (= next swath start; if that swath is in a
    segment we did not download, start + median swath duration) and the midpoint estimate.

    Output: dict {volcano: {"scan_mid", "scan_start", "scan_end" (datetime UTC),
                            "full_disk_line" (float)}}; {} if the band is missing.
    """
    band_files = sorted(path for path in dat_file_list if f"_{band}_" in os.path.basename(path))
    if not band_files:
        return {}
    projection = None
    all_lines, all_mjd = [], []
    for dat_path in band_files:
        projection, line_numbers, observation_mjd = read_hsd_projection_and_line_times(dat_path)
        all_lines.append(line_numbers)
        all_mjd.append(observation_mjd)
    line_array = np.concatenate(all_lines)
    mjd_array = np.concatenate(all_mjd)
    order = np.lexsort((line_array, mjd_array))
    # Swath starts: the first (smallest) line at which each distinct time appears.
    swath_mjd, first_index = np.unique(mjd_array[order], return_index=True)
    swath_first_line = line_array[order][first_index]
    swath_order = np.argsort(swath_first_line)
    swath_first_line, swath_mjd = swath_first_line[swath_order], swath_mjd[swath_order]
    median_swath_days = float(np.median(np.diff(swath_mjd))) if len(swath_mjd) > 1 else 29.0 / 86400

    scan_times = {}
    for volcano, (summit_lat_deg, summit_lon_deg, _elev_m) in volcano_table.items():
        summit_line = full_disk_line_of(summit_lat_deg, summit_lon_deg, projection)
        swath_index = int(np.searchsorted(swath_first_line, summit_line, side="right")) - 1
        if swath_index < 0:
            continue  # summit north of the downloaded segments
        start_mjd = swath_mjd[swath_index]
        end_mjd = swath_mjd[swath_index + 1] if swath_index + 1 < len(swath_mjd) else start_mjd + median_swath_days
        scan_times[volcano] = {"scan_start": mjd_to_datetime(start_mjd), "scan_end": mjd_to_datetime(end_mjd),
                               "scan_mid": mjd_to_datetime((start_mjd + end_mjd) / 2), "full_disk_line": float(summit_line)}
    return scan_times


def crop_filepath(run_dir, volcano, slot_time, satellite):
    """Crop path: <run>/crops/<volcano_tag>/<YYYY>/<MMDD>/HS_<sat>_<YYYYMMDD>_<HHMM>_<volcano_tag>.nc"""
    volcano_tag = volcano.lower().replace(" ", "_").replace("-", "_")
    return os.path.join(run_dir, "crops", volcano_tag, f"{slot_time:%Y}", f"{slot_time:%m%d}",
                        f"HS_{satellite}_{slot_time:%Y%m%d_%H%M}_{volcano_tag}.nc")




def band_list_for_slot(slot_time, volcano_table, bands_full, bands_night):
    """
    Band set for one slot, decided by the slot time ONLY (not by which event or stage asked
    for it), so every stage and every resume produces the same crop content.
    Visible/near-IR bands (B01-B04) are dropped only when the sun is well below the horizon
    (SZA > NIGHT_ONLY_MIN_SOLAR_ZENITH_DEG) at ALL catalogue summits; otherwise all bands.
    """
    all_dark = all(events.solar_zenith_deg(slot_time, lat_deg, lon_deg) > NIGHT_ONLY_MIN_SOLAR_ZENITH_DEG
                   for lat_deg, lon_deg, _elev_m in volcano_table.values())
    return (bands_night, "night_bands") if all_dark else (bands_full, "all_bands")


def crop_to_part_files(dat_file_list, band_list, band_set_name, volcano_table, half_width_deg,
                       run_dir, slot_time, satellite, n_threads):
    """
    Read the slot's decompressed HSD segments with satpy and write one CF NetCDF crop per
    volcano as '<final>.part'. Nothing is committed here (see commit_crops).

    Inputs:  dat_file_list (decompressed .DAT paths), band_list, band_set_name, volcano_table,
             half_width_deg (deg), run_dir, slot_time, satellite, n_threads (dask threads)
    Output:  dict {volcano: {"part": path, "final": path, "shapes": {band: (rows, cols)}}}
    """
    # Imported here so --help, shard making and the slot listing work without satpy.
    import dask
    from satpy import Scene

    # Small dask chunks (4 MiB, ~1100 x 1100 px for B03) so a ~0.6 deg crop only reads and
    # calibrates the chunks it overlaps (profiled 2026-11-19: 4.2 s vs ~110 s default chunks).
    # num_workers: use the cores PBS granted, not every core of the node.
    with dask.config.set({"array.chunk-size": "4MiB", "scheduler": "threads", "num_workers": n_threads}):
        scene = Scene(reader="ahi_hsd", filenames=dat_file_list)
        scene.load(band_list)  # default calibration: reflectance (B01-06), brightness_temperature (B07-16)

        # Define every volcano's crop first, then compute them all in ONE dask graph.
        cropped_scenes = {}
        for volcano, (summit_lat_deg, summit_lon_deg, _summit_elev_m) in volcano_table.items():
            crop_box = (summit_lon_deg - half_width_deg, summit_lat_deg - half_width_deg,
                        summit_lon_deg + half_width_deg, summit_lat_deg + half_width_deg)
            cropped_scenes[volcano] = scene.crop(ll_bbox=crop_box)
        crop_keys = [(volcano, band) for volcano in cropped_scenes for band in band_list]
        computed_arrays = dask.compute(*[cropped_scenes[volcano][band].data for volcano, band in crop_keys])
        for (volcano, band), computed_array in zip(crop_keys, computed_arrays):
            # Swap the lazy array for the computed one; attributes (area, times, units) are kept.
            cropped_scenes[volcano][band] = cropped_scenes[volcano][band].copy(data=computed_array)

    # Per-volcano scan time window from the HSD block-9 swath table (B13 is in both band sets).
    scan_band = "B13" if "B13" in band_list else "B07"
    scan_times = summit_scan_times(dat_file_list, volcano_table, band=scan_band)
    # Both VIS/NIR calibrations (nominal = R21, updated = satpy default used here), for exact conversion later.
    vis_calibration = read_vis_calibration_coefficients(dat_file_list, band_list)

    # Group bands by native resolution: one area (grid) per NetCDF group.
    group_map = {}
    for band in band_list:
        group_map.setdefault(RESOLUTION_GROUP[resolution_code_for(band, slot_time)], []).append(band)
    band_resolution_text = ",".join(f"{band}:{resolution_code_for(band, slot_time)}" for band in band_list)

    crop_results = {}
    for volcano, cropped_scene in cropped_scenes.items():
        summit_lat_deg, summit_lon_deg, summit_elev_m = volcano_table[volcano]
        header_attributes = {
            "volcano": volcano, "summit_lat_deg": summit_lat_deg, "summit_lon_deg": summit_lon_deg,
            "summit_elev_m": summit_elev_m, "nominal_slot_utc": slot_time.strftime("%Y-%m-%dT%H:%M"),
            "satellite": satellite, "crop_half_width_deg": half_width_deg,
            "band_set": band_set_name, "bands": ",".join(band_list),
            # Per-band HSD resolution actually fetched (R05 0.5 km, R10 1 km, R20 2 km).
            # Pre-2020 crops have B01/B02/B04 at R20 (2 km), not native 1 km.
            "band_resolution_codes": band_resolution_text,
            "source_archive_layout": "full_disk_S0101" if is_full_disk_archive(slot_time) else "segments_Sxx10",
            "geolocation_note": "satpy ahi_hsd fixed-grid navigation at the ellipsoid; NO parallax correction",
            # B01-B06 reflectance: satpy calib_mode='update' (JMA updated VIS coefficients when non-zero),
            # NO Earth-Sun distance correction (multiply by d^2 for 1-AU-normalised reflectance, as R21 does).
            "reflectance_calibration_note": ("satpy ahi_hsd calib_mode=update; JMA albedo = pi*L/E0, NOT divided by "
                                             "cos(solar zenith) and no Earth-Sun distance correction; see "
                                             "vis_calibration_coefficients for nominal (R21) vs updated"),
            "vis_calibration_coefficients": json.dumps(vis_calibration),
        }
        if volcano in scan_times:
            scan = scan_times[volcano]
            header_attributes.update({
                "summit_scan_time_utc": scan["scan_mid"].strftime("%Y-%m-%dT%H:%M:%S"),
                "summit_scan_swath_start_utc": scan["scan_start"].strftime("%Y-%m-%dT%H:%M:%S"),
                "summit_scan_swath_end_utc": scan["scan_end"].strftime("%Y-%m-%dT%H:%M:%S"),
                "summit_full_disk_line": round(scan["full_disk_line"], 1),
                "scan_time_note": f"{scan_band} block-9 swath containing the summit line; true time lies within the swath (about +/-15 s)",
            })
        final_path = crop_filepath(run_dir, volcano, slot_time, satellite)
        part_path = final_path + ".part"
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        with warnings.catch_warnings():
            # The CF writer warns about attribute types it converts; not an error.
            warnings.simplefilter("ignore", UserWarning)
            cropped_scene.save_datasets(writer="cf", filename=part_path, groups=group_map,
                                        include_lonlats=True, header_attrs=header_attributes)
        crop_results[volcano] = {"part": part_path, "final": final_path,
                                 "shapes": {band: cropped_scene[band].shape for band in band_list}}
    return crop_results


def verify_crop(crop_path, expected_band_list):
    """
    Verification of one crop file: opens, holds exactly the expected bands, every band has
    finite data, lat/lon are finite, and the attributes the analysis adapter needs exist.
    Data gaps: if EVERY band of this volcano is all-NaN (e.g. Marapi at 14:00 UTC in the March
    2024 eclipse season while the other volcanoes have data), the crop is accepted and marked
    with the global attribute data_gap, so the other volcanoes of the slot are not lost and the
    slot is not retried forever. SWIR reflectance (B05/B06) may be all-NaN in night crops.
    Output: '' if fine (or a marked data gap), otherwise a short problem description.
    """
    import netCDF4
    try:
        with netCDF4.Dataset(crop_path) as crop_dataset:
            is_night_crop = crop_dataset.getncattr("band_set") == "night_bands" if "band_set" in crop_dataset.ncattrs() else False
            found_bands, empty_bands = [], []
            for group in crop_dataset.groups.values():
                for variable_name, variable in group.variables.items():
                    if variable_name.startswith("B") and len(variable_name) == 3:
                        found_bands.append(variable_name)
                        if not np.isfinite(variable[:]).any():
                            empty_bands.append(variable_name)
                if not np.isfinite(group.variables["latitude"][:]).all():
                    return "non-finite latitude"
            if sorted(found_bands) != sorted(expected_band_list):
                return f"bands {sorted(found_bands)} != expected {sorted(expected_band_list)}"
            # Attributes the analysis adapter (scripts/himawari/common/hsd_as_r21.py) relies on.
            missing_attributes = [name for name in ("summit_scan_time_utc", "summit_scan_swath_start_utc",
                                                    "vis_calibration_coefficients", "nominal_slot_utc")
                                  if name not in crop_dataset.ncattrs()]
            if missing_attributes:
                return f"missing attributes {missing_attributes}"
        whole_volcano_gap = bool(empty_bands) and sorted(empty_bands) == sorted(found_bands)
        if whole_volcano_gap:
            with netCDF4.Dataset(crop_path, "a") as crop_dataset:
                crop_dataset.setncattr("data_gap", "no valid data in any band for this volcano (all NaN)")
            return ""
        unexpected_empty = [band for band in empty_bands if not (is_night_crop and band in ("B05", "B06"))]
        if unexpected_empty:
            return f"{','.join(unexpected_empty)} all non-finite"
    except (OSError, KeyError) as error:
        return f"cannot read: {error}"
    return ""


def _has_data_gap(crop_path):
    """True if verify_crop marked this crop as a whole-volcano data gap."""
    import netCDF4
    with netCDF4.Dataset(crop_path) as crop_dataset:
        return "data_gap" in crop_dataset.ncattrs()


def remove_files(path_list):
    """Remove the given files if they exist (staging clean-up); never directories."""
    for path in path_list:
        if os.path.isfile(path):
            os.remove(path)


def read_marker_slots(log_dir, prefix):
    """Slot tags (YYYYMMDD_HHMM) listed in <log_dir>/<prefix>*.txt (one tag + reason per line)."""
    slot_tags = set()
    for marker_path in glob.glob(os.path.join(log_dir, f"{prefix}*.txt")):
        with open(marker_path) as marker_file:
            slot_tags.update(line.split()[0] for line in marker_file if line.strip())
    return slot_tags


def process_slot(slot_time, config, run_dir, volcano_table, session, n_threads, log_dir, worker_name, keep_raw_slots):
    """
    Download, crop, verify and commit one slot. Never raises for slot-level problems:
    returns (status, satellite, band_set_name, downloaded_bytes, download_s, crop_s, message).

    Statuses: OK, SKIPPED_DONE, NO_DATA (housekeeping slot or every file absent; recorded so
    it is not retried), PARTIAL_NOT_CROPPED (some files absent; recorded), DOWNLOAD_FAILED
    (network; .bz2 kept for the retry), CROP_PROBLEM / EXCEPTION (nothing committed).
    """
    satellite = events.himawari_satellite_for_date(slot_time.date())
    slot_tag = slot_time.strftime("%Y%m%d_%H%M")
    band_list, band_set_name = band_list_for_slot(slot_time, volcano_table,
                                                  config["BANDS_FULL"].split(","), config["BANDS_NIGHT"].split(","))
    marker_suffix = f"_{worker_name}" if worker_name else ""

    # --- Housekeeping slots: JMA does not observe the full disk at 02:40 and 14:40 UTC ---
    if slot_time.strftime("%H%M") in HOUSEKEEPING_HHMM:
        return "NO_DATA", satellite, band_set_name, 0, 0.0, 0.0, "housekeeping slot (no full disk)"

    # --- Resume: skip when every volcano's crop already exists (crops are committed only after verification) ---
    if all(os.path.exists(crop_filepath(run_dir, volcano, slot_time, satellite)) for volcano in volcano_table):
        return "SKIPPED_DONE", satellite, band_set_name, 0, 0.0, 0.0, "all crops exist"

    slot_staging_dir = os.path.join(run_dir, "staging", slot_tag)
    os.makedirs(slot_staging_dir, exist_ok=True)
    segment_list = [int(segment) for segment in config["SEGMENTS"].split(",")]
    bucket = config["BUCKET_H08"] if satellite == "H08" else config["BUCKET_H09"]
    key_list = hsd_keys_for_slot(slot_time, satellite, band_list, segment_list, config["BUCKET_PREFIX"])
    bz2_path_list = [os.path.join(slot_staging_dir, os.path.basename(key)) for key in key_list]
    dat_path_list = [path[:-4] for path in bz2_path_list]
    crop_results = {}

    try:
        # --- Parallel HTTPS downloads (threads: network I/O only) ---
        slot_t0 = time.time()
        download_status = {}
        downloaded_bytes = 0
        with ThreadPoolExecutor(max_workers=int(config["N_STREAMS"])) as executor:
            futures = {executor.submit(download_one, session, f"https://{bucket}.s3.amazonaws.com/{key}", local_path,
                                       int(config["DOWNLOAD_ATTEMPTS"]), int(config["RETRY_WAIT_S"])): key
                       for key, local_path in zip(key_list, bz2_path_list)}
            for future in as_completed(futures):
                status, n_bytes = future.result()
                download_status[futures[future]] = status
                downloaded_bytes += n_bytes
        download_s = time.time() - slot_t0
        n_ok = sum(1 for status in download_status.values() if status == "OK")
        n_missing = sum(1 for status in download_status.values() if status == "NOT_ON_SERVER")
        n_failed = len(key_list) - n_ok - n_missing

        if n_failed:
            # Network problem: keep the complete .bz2 files so the retry only fetches the rest.
            remove_files([path + ".part" for path in bz2_path_list])
            return ("DOWNLOAD_FAILED", satellite, band_set_name, downloaded_bytes, download_s, 0.0,
                    f"{n_failed} failed, {n_missing} not on server")
        if n_missing:
            # Data absent on the server (not transient): record so the slot is not retried forever.
            status = "NO_DATA" if n_missing == len(key_list) else "PARTIAL_NOT_CROPPED"
            missing_keys = sorted(os.path.basename(key) for key, s in download_status.items() if s == "NOT_ON_SERVER")
            with open(os.path.join(log_dir, f"no_data_slots{marker_suffix}.txt"), "a") as marker_file:
                marker_file.write(f"{slot_tag}\t{status}\t{n_missing}/{len(key_list)} missing, e.g. {missing_keys[0]}\n")
            remove_files(bz2_path_list)
            os.rmdir(slot_staging_dir)
            return (status, satellite, band_set_name, downloaded_bytes, download_s, 0.0,
                    f"{n_missing}/{len(key_list)} files not on server (recorded, not retried)")

        # --- Decompress, crop to .part files, verify ALL, then commit ALL ---
        crop_t0 = time.time()
        decompress_bz2_files(bz2_path_list, n_threads)
        crop_results = crop_to_part_files(dat_path_list, band_list, band_set_name, volcano_table,
                                          float(config["CROP_HALF_WIDTH_DEG"]), run_dir, slot_time, satellite, n_threads)
        problems = [f"{volcano}: {problem}" for volcano, result in crop_results.items()
                    if (problem := verify_crop(result["part"], band_list))]
        crop_s = time.time() - crop_t0
        # A data gap is only plausible if some other volcano of the slot has data; if EVERY crop is
        # empty, something failed (navigation, crop box, decoding): fail the slot so it is retried.
        if not problems and all(_has_data_gap(result["part"]) for result in crop_results.values()):
            problems = ["all volcanoes empty (not accepted as a data gap)"]
        if problems:
            remove_files([result["part"] for result in crop_results.values()] + dat_path_list)
            return "CROP_PROBLEM", satellite, band_set_name, downloaded_bytes, download_s, crop_s, "; ".join(problems)
        for result in crop_results.values():
            os.replace(result["part"], result["final"])

        # --- Clean staging (keep raw files only for KEEP_RAW_SLOTS) ---
        if slot_tag not in keep_raw_slots:
            remove_files(bz2_path_list + dat_path_list)
            leftovers = os.listdir(slot_staging_dir)
            if leftovers:
                print(f"    note: staging {slot_staging_dir} not empty ({len(leftovers)} files), left in place", flush=True)
            else:
                os.rmdir(slot_staging_dir)
        shapes = next(iter(crop_results.values()))["shapes"]
        gap_volcanoes = [volcano for volcano, result in crop_results.items() if _has_data_gap(result["final"])]
        return ("OK", satellite, band_set_name, downloaded_bytes, download_s, crop_s,
                "shape B03={} B13={}".format(shapes.get("B03", "-"), shapes.get("B13", "-"))
                + (f"; DATA GAP (all NaN, crop marked): {','.join(gap_volcanoes)}" if gap_volcanoes else ""))

    except Exception as error:  # noqa: BLE001 -- one bad slot must not end a multi-day job
        # Log and continue; nothing is committed. Raw files are removed too, so a corrupt
        # download cannot make the slot fail again on every retry (they are re-fetched).
        traceback.print_exc()
        remove_files([result["part"] for result in crop_results.values()] + dat_path_list + bz2_path_list
                     + [path + ".part" for path in dat_path_list + bz2_path_list])
        return "EXCEPTION", satellite, band_set_name, 0, 0.0, 0.0, repr(error)[:300]


def read_slot_csv(slot_csv_path):
    """Read a slot CSV (column slot_utc; other columns ignored) -> list of slot datetimes."""
    if not os.path.exists(slot_csv_path):
        raise FileNotFoundError(f"Slot CSV not found: {slot_csv_path}")
    with open(slot_csv_path, newline="") as csv_file:
        return [dt.datetime.fromisoformat(row["slot_utc"]) for row in csv.DictReader(csv_file)]


def main():
    parser = argparse.ArgumentParser(description="Download Himawari HSD segments from AWS and crop all volcanoes.")
    parser.add_argument("--config", required=True, help="config/himawari/hsd_download.cfg")
    slot_group = parser.add_mutually_exclusive_group(required=True)
    slot_group.add_argument("--slots", help="comma list of UTC slots YYYY-MM-DDTHH:MM")
    slot_group.add_argument("--slot-csv", help="shard CSV from make_hsd_shards.py (column slot_utc)")
    parser.add_argument("--run-name", required=True, help="sub-folder of DATA_ROOT, e.g. _test or full")
    parser.add_argument("--worker-name", default="", help="PBS worker tag; status goes to logs/slot_status_<worker>.tsv")
    arguments = parser.parse_args()

    # --- Configuration ---
    config = read_config(arguments.config)
    if not os.path.isdir(config["DATA_ROOT"]):
        raise FileNotFoundError(f"DATA_ROOT does not exist (typo in the config?): {config['DATA_ROOT']}")
    run_dir = os.path.join(config["DATA_ROOT"], arguments.run_name)
    log_dir = os.path.join(run_dir, "logs")
    os.makedirs(os.path.join(run_dir, "staging"), exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    # Threads = cores granted by PBS (NCPUS), else the cores visible to Python.
    n_threads = int(os.environ.get("NCPUS") or os.cpu_count() or 1)
    keep_raw_slots = set(filter(None, config.get("KEEP_RAW_SLOTS", "").split(",")))

    print(f"[1/3] Reading volcanoes from {config['EVENTS_CSV']} and the slot list...", flush=True)
    volcano_table = events.volcano_table(events.load_events(config["EVENTS_CSV"]))
    if arguments.slots:
        slot_list = [dt.datetime.fromisoformat(text) for text in arguments.slots.split(",")]
    else:
        slot_list = read_slot_csv(arguments.slot_csv)
    no_data_slots = read_marker_slots(log_dir, "no_data_slots")
    print(f"  {len(volcano_table)} volcanoes, {len(slot_list)} slots ({len(no_data_slots)} known no-data slots skipped), "
          f"segments {config['SEGMENTS']}, {n_threads} threads, run dir {run_dir}", flush=True)

    # --- HTTP session: connection pool as large as the number of parallel streams ---
    session = requests.Session()
    n_streams = int(config["N_STREAMS"])
    session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=n_streams))
    logging.getLogger("urllib3").setLevel(logging.ERROR)

    # --- Loop over slots ---
    print(f"[2/3] Downloading + cropping ({n_streams} streams)...", flush=True)
    # One status file per worker: parallel appends to one shared file on NFS can interleave.
    status_name = f"slot_status_{arguments.worker_name}.tsv" if arguments.worker_name else "slot_status.tsv"
    status_path = os.path.join(log_dir, status_name)
    status_counts = {}
    loop_t0 = time.time()
    for slot_index, slot_time in enumerate(slot_list, start=1):
        slot_tag = slot_time.strftime("%Y%m%d_%H%M")
        if slot_tag in no_data_slots:
            status_counts["NO_DATA_KNOWN"] = status_counts.get("NO_DATA_KNOWN", 0) + 1
            continue
        (status, satellite, band_set_name, downloaded_bytes, download_s, crop_s, message) = process_slot(
            slot_time, config, run_dir, volcano_table, session, n_threads, log_dir, arguments.worker_name, keep_raw_slots)
        status_counts[status] = status_counts.get(status, 0) + 1
        if status != "SKIPPED_DONE":
            with open(status_path, "a") as status_file:
                status_file.write("\t".join([dt.datetime.now().isoformat(timespec="seconds"), slot_tag, satellite,
                                             band_set_name, status, str(downloaded_bytes), f"{download_s:.1f}",
                                             f"{crop_s:.1f}", message]) + "\n")
        # Progress with a running ETA from the measured mean time per slot.
        elapsed_s = time.time() - loop_t0
        eta_h = elapsed_s / slot_index * (len(slot_list) - slot_index) / 3600
        print(f"  [{slot_index}/{len(slot_list)}] {slot_tag} {satellite} {band_set_name}: {status} "
              f"{downloaded_bytes / 1e6:.0f} MB, download {download_s:.1f}s, crop {crop_s:.1f}s  {message}  "
              f"(ETA {eta_h:.1f} h)", flush=True)

    print(f"[3/3] Finished slot loop: " + ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())), flush=True)
    print(f"Done. Crops in {os.path.join(run_dir, 'crops')}, status in {status_path}", flush=True)
    # Non-zero exit when slots failed for retryable reasons, so PBS shows the job needs a resubmit.
    n_retryable = sum(status_counts.get(name, 0) for name in ("DOWNLOAD_FAILED", "CROP_PROBLEM", "EXCEPTION"))
    sys.exit(1 if n_retryable else 0)


if __name__ == "__main__":
    main()
