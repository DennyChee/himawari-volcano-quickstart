# Usage:       from toolkit import request
#              volcano = request.catalogue_volcano("Marapi")      # or request.custom_volcano("Dukono", 1.693, 127.894, 1229)
#              slot_list = request.build_slots(start="2023-12-03T06:00", end="2023-12-03T09:00", cadence_min=10)
#              slot_list = request.filter_day_night(slot_list, volcano, keep="night")
#              print(request.estimate_volume(slot_list, volcano, ["B07", "B13", "B14", "B15"]))
# Description: What to download: the volcano (catalogue or custom lat/lon), the list of nominal
#              Himawari slot times (single time, list, or period + cadence), a day/night filter,
#              the full-disk segments that hold the crop box, and a download-volume estimate
#              from the real file sizes on the NOAA AWS bucket (HTTP HEAD, no download).
# Date:        2026-12-08

import datetime as dt
import math
import os
import sys

import requests

# Re-use the downloader's rules (archive layout, band resolutions, housekeeping slots) and the
# shared solar-zenith / satellite-switch logic, so the notebook follows exactly the same rules.
_HIMAWARI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HIMAWARI_DIR, "download"))
sys.path.insert(0, os.path.join(os.path.dirname(_HIMAWARI_DIR), "common"))
import events  # noqa: E402
import hsd_download_crop as hsd  # noqa: E402

# --- Catalogue volcanoes (summit lat deg, lon deg, elevation m), copied from config/case_study_events.csv
#     (2026-12-08) so the notebook also works without the catalogue file. These 8 passed the HSD
#     coastline location check (stage P, 2026-12-03); custom locations are NOT location-checked. ---
CATALOGUE_VOLCANOES = {
    "Awu": (3.689, 125.447, 1318.0),
    "Kanlaon": (10.412, 123.132, 2435.0),
    "Lewotobi Laki-laki": (-8.542, 122.775, 1584.0),
    "Marapi": (-0.381, 100.473, 2891.0),
    "Merapi": (-7.540, 110.446, 2910.0),
    "Mayon": (13.257, 123.685, 2462.0),
    "Ruang": (2.300, 125.370, 725.0),
    "Semeru": (-8.108, 112.922, 3657.0),
}

# --- Himawari full-disk geometry (nominal, JMA HSD header values for the 2 km bands) ---
SUB_SATELLITE_LON_DEG = 140.7          # H08 and H09 nominal position
FULL_DISK_LINES_2KM = 5500             # 2 km lines in the full disk
LINES_PER_SEGMENT_2KM = 550            # 10 segments of 550 lines each
NOMINAL_PROJECTION_2KM = {"earth_polar_radius": 6356.7523, "earth_equatorial_radius": 6378.137,
                          "distance_from_earth_center": 42164.0, "sub_lon": SUB_SATELLITE_LON_DEG,
                          "LOFF": 2750.5, "LFAC": 20466275}
# Rough bz2 file sizes (MB) used only if the HEAD request fails (measured order of magnitude, 2024 files).
FALLBACK_FILE_MB = {"R05": 40.0, "R10": 10.0, "R20": 3.0, "R05_FD": 325.0, "R10_FD": 85.0, "R20_FD": 25.0}
# Measured processing speed on the NTU HPC (2026-11-26 pilot): ~35 s per post-2020 slot (3 segments,
# all bands) and ~100 s per pre-2020 slot (whole full-disk files). Laptop speeds depend on the network.
SECONDS_PER_SLOT = {"segments": 35.0, "full_disk": 100.0}

ALL_BANDS = [f"B{number:02d}" for number in range(1, 17)]
VISIBLE_NIR_BANDS = ["B01", "B02", "B03", "B04"]
# Below this solar zenith (deg) the sun lights the summit: thermal hotspot plots are biased by
# sunlit slopes (DC 2026-11-24: clear summit ~5 K above the ring by day). Night = SZA >= 95 deg.
NIGHT_MIN_SOLAR_ZENITH_DEG = 95.0
DAY_MAX_SOLAR_ZENITH_DEG = 85.0


def volcano_tag(name):
    """File-name tag of a volcano, identical to the downloader's (lower case, '_' for space and '-')."""
    return name.lower().replace(" ", "_").replace("-", "_")


# The 0.02 deg analysis grid (JMA R21 grid: 60N-60S, 80E-200E) limits where a crop can be read.
R21_GRID_LAT_LIMIT_DEG = 60.0
R21_GRID_LON_MIN_DEG, R21_GRID_LON_MAX_DEG = 80.0, 200.0
MAX_USEFUL_VIEW_ZENITH_DEG = 70.0   # beyond this, pixels are huge and geolocation/parallax errors grow fast


def catalogue_volcano(name):
    """
    One of the 8 catalogue volcanoes as a dict.

    Inputs:  name - e.g. 'Marapi', 'Lewotobi Laki-laki' (case-insensitive)
    Output:  {'name', 'lat_deg', 'lon_deg', 'elev_m', 'is_catalogue': True}
    """
    for catalogue_name, (lat_deg, lon_deg, elev_m) in CATALOGUE_VOLCANOES.items():
        if catalogue_name.lower() == name.strip().lower():
            return {"name": catalogue_name, "lat_deg": lat_deg, "lon_deg": lon_deg, "elev_m": elev_m,
                    "is_catalogue": True}
    raise ValueError(f"{name!r} is not in the catalogue {list(CATALOGUE_VOLCANOES)}; use custom_volcano()")


def custom_volcano(name, lat_deg, lon_deg, elev_m=0.0, half_width_deg=0.65):
    """
    Any location as a 'volcano' dict (summit lat/lon in deg, east positive, 0-360 style east of 180;
    elevation in m). The crop box (+/- half_width_deg) must lie inside the 0.02 deg analysis grid
    (60N-60S, 80E-200E). The location has not been location-checked (use the sanity-check section).
    Name: letters, digits, space, '-' and '_' only (it becomes part of file names).
    """
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", name):
        raise ValueError(f"name {name!r}: use letters, digits, space, '-' or '_' only (it is used in file names)")
    margin_deg = half_width_deg + 0.1
    if not abs(lat_deg) <= R21_GRID_LAT_LIMIT_DEG - margin_deg:
        raise ValueError(f"lat {lat_deg} deg: crop would leave the analysis grid (|lat| <= {R21_GRID_LAT_LIMIT_DEG - margin_deg:.2f})")
    if not R21_GRID_LON_MIN_DEG + margin_deg <= lon_deg <= R21_GRID_LON_MAX_DEG - margin_deg:
        raise ValueError(f"lon {lon_deg} deg: crop would leave the analysis grid ({R21_GRID_LON_MIN_DEG + margin_deg:.2f} to "
                         f"{R21_GRID_LON_MAX_DEG - margin_deg:.2f} E; write e.g. 190 for 170 W)")
    cos_central = math.cos(math.radians(lat_deg)) * math.cos(math.radians(lon_deg - SUB_SATELLITE_LON_DEG))
    central_deg = math.degrees(math.acos(cos_central))
    if central_deg > 75.0:
        raise ValueError(f"({lat_deg}, {lon_deg}) is too close to the edge of the Himawari disk")
    if central_deg > MAX_USEFUL_VIEW_ZENITH_DEG - 10:   # VZA ~ central angle + ~10 deg at these distances
        print(f"  WARNING: {name} is far from the sub-satellite point (central angle {central_deg:.0f} deg): very oblique view")
    if volcano_tag(name) in {volcano_tag(known) for known in CATALOGUE_VOLCANOES}:
        known = catalogue_volcano(name)
        if abs(known["lat_deg"] - lat_deg) > 1e-3 or abs(known["lon_deg"] - lon_deg) > 1e-3:
            raise ValueError(f"{name!r} is a catalogue name with other coordinates; pick another name")
    return {"name": name, "lat_deg": float(lat_deg), "lon_deg": float(lon_deg), "elev_m": float(elev_m),
            "is_catalogue": False}


def _parse_time(value):
    """datetime from a datetime or an ISO string 'YYYY-MM-DDTHH:MM' (UTC, naive)."""
    return value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value).strip())


def build_slots(times=None, start=None, end=None, cadence_min=10):
    """
    List of nominal Himawari full-disk slot times (UTC).

    Inputs:  times       - one time or a list of times ('YYYY-MM-DDTHH:MM' or datetime); OR
             start, end  - period (inclusive) with cadence_min (10, 20, 30, 60, ... minutes)
    Output:  sorted list of datetimes on the 10-minute grid, without the 02:40 / 14:40 UTC
             housekeeping slots (JMA does not observe the full disk then).
    Times not on the 10-min grid are rounded DOWN to the slot that contains them (a full-disk
    scan takes 10 min; the crop's attributes give the summit's actual scan time).
    """
    if times is not None:
        time_list = [times] if isinstance(times, (str, dt.datetime)) else list(times)
        slot_list = [_parse_time(value) for value in time_list]
    elif start is not None and end is not None:
        if cadence_min % 10 != 0 or cadence_min <= 0:
            raise ValueError("cadence_min must be a positive multiple of 10 (Himawari full disk every 10 min)")
        slot_list, current_time, end_time = [], _parse_time(start), _parse_time(end)
        while current_time <= end_time:
            slot_list.append(current_time)
            current_time += dt.timedelta(minutes=cadence_min)
    else:
        raise ValueError("give times=..., or start=... and end=...")
    # Round down to the 10-minute slot; drop seconds.
    slot_list = [value.replace(minute=value.minute - value.minute % 10, second=0, microsecond=0) for value in slot_list]
    slot_list = sorted(set(slot_list))
    housekeeping = [value for value in slot_list if value.strftime("%H%M") in hsd.HOUSEKEEPING_HHMM]
    if housekeeping:
        print(f"  note: dropped {len(housekeeping)} housekeeping slot(s) at 02:40/14:40 UTC (no full disk)")
    earliest = dt.datetime(2015, 7, 7)
    if slot_list and slot_list[0] < earliest:
        raise ValueError(f"{slot_list[0]}: Himawari-8 operational data start 2015-07-07")
    return [value for value in slot_list if value.strftime("%H%M") not in hsd.HOUSEKEEPING_HHMM]


def summit_solar_zenith_deg(slot_time, volcano):
    """Approximate solar zenith angle (deg) at the summit at the nominal slot time (+5 min, mid-scan)."""
    return events.solar_zenith_deg(slot_time + dt.timedelta(minutes=5), volcano["lat_deg"], volcano["lon_deg"])


def filter_day_night(slot_list, volcano, keep="all"):
    """
    Keep only day, night or all slots, judged by the summit solar zenith angle (SZA).

    Inputs:  keep - 'night' (SZA >= 95 deg: sun well below the horizon; use for thermal hotspots),
                    'day' (SZA <= 85 deg: visible bands usable), or 'all'
    Output:  filtered list of slot datetimes (twilight 85-95 deg is dropped by 'day' and 'night')
    """
    if keep == "all":
        return list(slot_list)
    if keep == "night":
        return [value for value in slot_list if summit_solar_zenith_deg(value, volcano) >= NIGHT_MIN_SOLAR_ZENITH_DEG]
    if keep == "day":
        return [value for value in slot_list if summit_solar_zenith_deg(value, volcano) <= DAY_MAX_SOLAR_ZENITH_DEG]
    raise ValueError("keep must be 'all', 'day' or 'night'")


def satellite_for(slot_time):
    """
    'H08' before 2022-12-13, 'H09' from then (JMA operational switch; same rule as the downloader).
    The switch happened during 2022-12-13 (UTC); slots early that day may only exist as H08 and are
    then reported as NO_DATA.
    """
    return events.himawari_satellite_for_date(slot_time.date())


def segments_for(volcano, half_width_deg):
    """
    Full-disk segments (1-10) that contain the crop box (summit lat +/- half_width_deg, plus a
    0.1 deg margin), from the nominal fixed-grid projection. Only used for 2020+ data; older
    data are whole full-disk files.
    """
    segment_set = set()
    for lat_deg in (volcano["lat_deg"] - half_width_deg - 0.1, volcano["lat_deg"] + half_width_deg + 0.1):
        for lon_deg in (volcano["lon_deg"] - half_width_deg - 0.1, volcano["lon_deg"] + half_width_deg + 0.1):
            line = float(hsd.full_disk_line_of(lat_deg, lon_deg, NOMINAL_PROJECTION_2KM))
            segment_set.add(min(10, max(1, math.ceil(line / LINES_PER_SEGMENT_2KM))))
    low, high = min(segment_set), max(segment_set)
    return list(range(low, high + 1))


def bands_for_slot(slot_time, volcano, band_list):
    """
    Bands actually fetched for one slot: the requested bands, plus B13 (always: the crop's scan
    time and 2 km grid come from it), minus B01-B04 at night (dark; saves volume).
    Output: (band_list, band_set_name) with band_set_name 'all_bands' or 'night_bands'.
    """
    bands_full, bands_night = band_sets(band_list)
    # Same decision function as the downloader (sun at the nominal slot time), so the estimate
    # and the crop contents always agree.
    return hsd.band_list_for_slot(slot_time, volcano_table_of(volcano), bands_full, bands_night)


def band_sets(band_list):
    """(bands for day slots, bands for night slots): requested + B13, night without B01-B04."""
    wanted = sorted(set(band_list) | {"B13"})
    unknown = [band for band in wanted if band not in ALL_BANDS]
    if unknown:
        raise ValueError(f"unknown bands {unknown}; valid: B01..B16")
    return wanted, [band for band in wanted if band not in VISIBLE_NIR_BANDS]


def volcano_table_of(volcano):
    """The downloader's volcano table {name: (lat_deg, lon_deg, elev_m)} for one volcano dict."""
    return {volcano["name"]: (volcano["lat_deg"], volcano["lon_deg"], volcano["elev_m"])}


def _file_size_mb(url):
    """Size (MB) of a file on the public bucket from an HTTP HEAD request; None if unknown/absent."""
    try:
        response = requests.head(url, timeout=20)
    except requests.RequestException:
        return None
    if response.status_code != 200 or "Content-Length" not in response.headers:
        return None
    return int(response.headers["Content-Length"]) / 1e6


def estimate_volume(slot_list, volcano, band_list, half_width_deg=0.65, check_server=True):
    """
    Download volume and time estimate (nothing is downloaded).

    Method:  for the FIRST slot of each archive layout (pre-2020 full-disk files / 2020+ segments)
             and band set, the exact file sizes are read from the bucket with HTTP HEAD requests;
             every other slot of that kind is assumed to be the same size (sizes vary ~10-20 %
             with scene content). Time uses the measured NTU HPC speeds (SECONDS_PER_SLOT).
    Output:  dict with n_slots, n_presegment (pre-2020) slots, total_gb, hours, segments, and
             a per-kind breakdown; also printed.
    """
    segment_list = segments_for(volcano, half_width_deg)
    kind_sizes_mb, kind_counts = {}, {}
    for slot_time in slot_list:
        bands, band_set_name = bands_for_slot(slot_time, volcano, band_list)
        layout = "full_disk" if hsd.is_full_disk_archive(slot_time) else "segments"
        kind = (layout, band_set_name)
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if kind in kind_sizes_mb:
            continue
        satellite = satellite_for(slot_time)
        bucket = "noaa-himawari8" if satellite == "H08" else "noaa-himawari9"
        size_mb = 0.0
        for key in hsd.hsd_keys_for_slot(slot_time, satellite, bands, segment_list, "AHI-L1b-FLDK"):
            measured_mb = _file_size_mb(f"https://{bucket}.s3.amazonaws.com/{key}") if check_server else None
            if measured_mb is None:
                resolution_code = key.split("_FLDK_")[1][:3]
                measured_mb = FALLBACK_FILE_MB[resolution_code + ("_FD" if layout == "full_disk" else "")]
            size_mb += measured_mb
        kind_sizes_mb[kind] = size_mb
    total_mb = sum(kind_sizes_mb[kind] * count for kind, count in kind_counts.items())
    total_s = sum(SECONDS_PER_SLOT[kind[0]] * count for kind, count in kind_counts.items())
    summary = {"n_slots": len(slot_list),
               "n_presegment_slots": sum(count for kind, count in kind_counts.items() if kind[0] == "full_disk"),
               "segments": segment_list, "total_gb": total_mb / 1e3, "hours": total_s / 3600,
               "per_kind": {f"{layout}/{band_set}": {"slots": kind_counts[(layout, band_set)],
                                                     "mb_per_slot": round(kind_sizes_mb[(layout, band_set)], 1)}
                            for (layout, band_set) in kind_counts}}
    print(f"  {summary['n_slots']} slots ({summary['n_presegment_slots']} pre-2020 = whole full-disk files), "
          f"segments {segment_list} for 2020+")
    for kind_name, kind_info in summary["per_kind"].items():
        print(f"    {kind_name:24s} {kind_info['slots']:6d} slots x {kind_info['mb_per_slot']:7.1f} MB")
    print(f"  Download ~{summary['total_gb']:.2f} GB (deleted after cropping), "
          f"~{summary['hours']:.1f} h at NTU-HPC speed; crops are ~1-3 MB per slot.")
    return summary
