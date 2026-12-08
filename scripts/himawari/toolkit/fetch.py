#!/usr/bin/env python
# Usage:       (notebook)  from toolkit import fetch
#                          status_table = fetch.download_and_crop(slot_list, volcano, band_list, data_dir="~/himawari_data")
#              (batch)     python -m toolkit.fetch --request <data_dir>/<run>/requests/request_<tag>.json
#                          (the JSON + slot CSV + an example PBS script are written by fetch.write_batch_request)
# Description: Download Himawari-8/9 AHI HSD data from the public NOAA AWS bucket and crop one
#              volcano per slot, by calling the chapter's downloader (scripts/himawari/download/
#              hsd_download_crop.process_slot) with a one-volcano table and the requested bands.
#              Existing crops are re-used: first the user's own run folder, then any extra crop
#              roots given (e.g. the chapter's crops on the NTU HPC). Resumable.
# Date:        2026-12-08

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time

import requests

# Package import works both as 'toolkit.fetch' and when run with 'python -m toolkit.fetch'.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit import request as req  # noqa: E402

hsd = req.hsd  # the downloader module (already imported by request.py)

# Download settings (same as config/himawari/hsd_download.cfg except for bands, segments, half width).
DEFAULT_SETTINGS = {"BUCKET_H08": "noaa-himawari8", "BUCKET_H09": "noaa-himawari9", "BUCKET_PREFIX": "AHI-L1b-FLDK",
                    "N_STREAMS": "8", "DOWNLOAD_ATTEMPTS": "4", "RETRY_WAIT_S": "30"}
# Above this many slots the notebook refuses to download in the foreground and writes a batch request.
MAX_NOTEBOOK_SLOTS = 50


class StopNotebook(Exception):
    """
    Raised to stop a notebook run on purpose (e.g. no data to work with). Jupyter stops 'Run All' at
    the cell, and IPython shows only the message (via _render_traceback_), not a traceback.
    """

    def _render_traceback_(self):
        return [str(self)]


def run_dir_of(data_dir, run_name):
    """Absolute run folder <data_dir>/<run_name> (created if missing)."""
    run_dir = os.path.join(os.path.abspath(os.path.expanduser(data_dir)), run_name)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "staging"), exist_ok=True)
    return run_dir


def _crop_attributes(crop_path):
    """Global attributes of a crop (dict); empty dict if unreadable."""
    import netCDF4
    try:
        with netCDF4.Dataset(crop_path) as dataset:
            return {name: dataset.getncattr(name) for name in dataset.ncattrs()}
    except OSError:
        return {}


def crop_is_usable(crop_path, volcano, needed_bands, half_width_deg):
    """
    True if an existing crop holds the needed bands, is centred on this volcano (< 0.001 deg) and
    covers at least the requested half width (crops of other runs may be smaller or larger).
    """
    attributes = _crop_attributes(crop_path)
    if not attributes:
        return False
    same_place = (abs(float(attributes.get("summit_lat_deg", 999)) - volcano["lat_deg"]) < 1e-3
                  and abs(float(attributes.get("summit_lon_deg", 999)) - volcano["lon_deg"]) < 1e-3)
    has_bands = set(needed_bands) <= set(str(attributes.get("bands", "")).split(","))
    big_enough = float(attributes.get("crop_half_width_deg", 0)) >= half_width_deg - 1e-6
    return same_place and has_bands and big_enough


def find_existing_crop(slot_time, volcano, needed_bands, half_width_deg, crop_roots):
    """Path of the first usable existing crop for this slot among the run folders in crop_roots, else None."""
    satellite = req.satellite_for(slot_time)
    for root in crop_roots:
        path = hsd.crop_filepath(root, volcano["name"], slot_time, satellite)
        if os.path.exists(path) and crop_is_usable(path, volcano, needed_bands, half_width_deg):
            return path
    return None


def _settings(volcano, band_list, half_width_deg):
    """Downloader config dict for one volcano and band list."""
    bands_full, bands_night = req.band_sets(band_list)
    settings = dict(DEFAULT_SETTINGS)
    settings.update({"BANDS_FULL": ",".join(bands_full), "BANDS_NIGHT": ",".join(bands_night),
                     "SEGMENTS": ",".join(str(segment) for segment in req.segments_for(volcano, half_width_deg)),
                     "CROP_HALF_WIDTH_DEG": str(half_width_deg)})
    return settings


def download_and_crop(slot_list, volcano, band_list, data_dir, run_name="quickstart", half_width_deg=0.65,
                      extra_crop_roots=(), n_threads=4, allow_many=False, ignore_no_data_markers=False):
    """
    Download + crop every slot (or re-use an existing crop) for one volcano.

    Inputs:  slot_list - nominal slot datetimes (request.build_slots)
             volcano - dict from request.catalogue_volcano / custom_volcano
             band_list - bands needed (B13 is always added; B01-B04 are dropped at night)
             data_dir, run_name - crops go to <data_dir>/<run_name>/crops/<volcano>/<YYYY>/<MMDD>/
             half_width_deg - crop half width (deg) around the summit
             extra_crop_roots - other run folders to search first for existing crops (read only)
             n_threads - threads for bz2 decompression and satpy/dask
             allow_many - set True to download more than MAX_NOTEBOOK_SLOTS slots in the foreground
             ignore_no_data_markers - retry slots that an earlier run found absent on the bucket (the
                              downloader records them in logs/no_data_slots*.txt and normally skips them)
    Output:  list of dicts (one per slot): slot_utc, status, crop_path, message
    """
    if len(slot_list) > MAX_NOTEBOOK_SLOTS and not allow_many:
        raise RuntimeError(f"{len(slot_list)} slots > {MAX_NOTEBOOK_SLOTS}: use fetch.write_batch_request() and run "
                           f"it as a batch job, or pass allow_many=True if you really want to wait here")
    run_dir = run_dir_of(data_dir, run_name)
    log_dir = os.path.join(run_dir, "logs")
    settings = _settings(volcano, band_list, half_width_deg)
    volcano_table = req.volcano_table_of(volcano)
    no_data_slots = set() if ignore_no_data_markers else hsd.read_marker_slots(log_dir, "no_data_slots")
    # Very recent slots may not be on the bucket yet (latency); the downloader would mark them NO_DATA for good.
    recent = [slot_time for slot_time in slot_list if dt.datetime.utcnow() - slot_time < dt.timedelta(hours=6)]
    if recent:
        print(f"  WARNING: {len(recent)} slot(s) are less than 6 h old and may not be on the bucket yet; if they come "
              f"back NO_DATA, rerun later with ignore_no_data_markers=True")
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=2,
                                                            pool_maxsize=int(settings["N_STREAMS"])))
    search_roots = [os.path.abspath(os.path.expanduser(root)) for root in extra_crop_roots]
    status_table = []
    loop_t0 = time.time()
    for slot_index, slot_time in enumerate(slot_list, start=1):
        slot_tag = slot_time.strftime("%Y%m%d_%H%M")
        needed_bands, _band_set = req.bands_for_slot(slot_time, volcano, band_list)
        # 1) own run folder or extra roots: re-use a crop that already holds the needed bands
        existing = find_existing_crop(slot_time, volcano, needed_bands, half_width_deg, [run_dir] + search_roots)
        if existing:
            gap_note = _crop_attributes(existing).get("data_gap", "")
            status_table.append({"slot_utc": slot_time, "status": "EXISTS_DATA_GAP" if gap_note else "EXISTS",
                                 "crop_path": existing, "message": gap_note})
            print(f"  [{slot_index}/{len(slot_list)}] {slot_tag}: existing crop {existing}"
                  + (f"  (DATA GAP: {gap_note})" if gap_note else ""))
            continue
        if slot_tag in no_data_slots:
            status_table.append({"slot_utc": slot_time, "status": "NO_DATA_KNOWN", "crop_path": None,
                                 "message": "listed in logs/no_data_slots*.txt"})
            continue
        # 2) own crop exists but lacks bands / is too small: move it aside (never delete), then re-fetch
        own_path = hsd.crop_filepath(run_dir, volcano["name"], slot_time, req.satellite_for(slot_time))
        if os.path.exists(own_path):
            aside_path = own_path + f".replaced_{dt.datetime.now():%Y%m%d%H%M%S}"
            os.replace(own_path, aside_path)
            print(f"    note: {os.path.basename(own_path)} lacked bands/extent; moved to {aside_path}")
        # 3) download + crop with the chapter's downloader
        (status, satellite, band_set_name, downloaded_bytes, download_s, crop_s, message) = hsd.process_slot(
            slot_time, settings, run_dir, volcano_table, session, n_threads, log_dir, "", set())
        crop_path = own_path if status in ("OK", "SKIPPED_DONE") else None
        status_table.append({"slot_utc": slot_time, "status": status, "crop_path": crop_path, "message": message})
        with open(os.path.join(log_dir, "slot_status.tsv"), "a") as status_file:
            status_file.write("\t".join([dt.datetime.now().isoformat(timespec="seconds"), slot_tag, satellite,
                                         band_set_name, status, str(downloaded_bytes), f"{download_s:.1f}",
                                         f"{crop_s:.1f}", message]) + "\n")
        elapsed_s = time.time() - loop_t0
        print(f"  [{slot_index}/{len(slot_list)}] {slot_tag} {satellite} {band_set_name}: {status} "
              f"{downloaded_bytes / 1e6:.0f} MB, download {download_s:.1f}s, crop {crop_s:.1f}s {message} "
              f"(elapsed {elapsed_s / 60:.1f} min)", flush=True)
    counts = {}
    for row in status_table:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("  Summary: " + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())))
    return status_table


def write_batch_request(slot_list, volcano, band_list, data_dir, run_name="quickstart", half_width_deg=0.65,
                        extra_crop_roots=(), pbs_project="<your_project>", pbs_queue="<your_queue>", ncpus=4,
                        mem_gb=8):
    """
    Write a request JSON + slot CSV + an example PBS script for a long download, to run outside
    the notebook. Nothing is submitted. Output: dict with the three paths (also printed).
    """
    run_dir = run_dir_of(data_dir, run_name)
    request_dir = os.path.join(run_dir, "requests")
    os.makedirs(request_dir, exist_ok=True)
    request_tag = f"{req.volcano_tag(volcano['name'])}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    slot_csv = os.path.join(request_dir, f"slots_{request_tag}.csv")
    with open(slot_csv, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["slot_utc"])
        for slot_time in slot_list:
            writer.writerow([slot_time.strftime("%Y-%m-%dT%H:%M")])
    request_json = os.path.join(request_dir, f"request_{request_tag}.json")
    with open(request_json, "w") as json_file:
        json.dump({"volcano": volcano, "band_list": list(band_list), "data_dir": os.path.abspath(os.path.expanduser(data_dir)),
                   "run_name": run_name, "half_width_deg": half_width_deg, "slot_csv": slot_csv,
                   "extra_crop_roots": list(extra_crop_roots)}, json_file, indent=2)
    himawari_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "himawari")
    # Walltime from the measured speed with a 2x margin, at least 1 h.
    hours = max(1, int(2 * req.estimate_volume(slot_list, volcano, band_list, half_width_deg, check_server=False)["hours"]) + 1)
    pbs_script = os.path.join(request_dir, f"run_{request_tag}.pbs")
    with open(pbs_script, "w") as pbs_file:
        pbs_file.write(f"""#!/bin/bash
# Usage:       qsub {pbs_script}   (edit project/queue first; or run the python line directly in a terminal)
# Description: Himawari HSD download + crop for {volcano['name']}, {len(slot_list)} slots (toolkit.fetch batch mode).
# Date:        {dt.date.today():%Y-%m-%d}
#PBS -N hsd_{req.volcano_tag(volcano['name'])[:10]}
#PBS -P {pbs_project}
#PBS -q {pbs_queue}
#PBS -l select=1:ncpus={ncpus}:mem={mem_gb}gb
#PBS -l walltime={hours}:00:00
#PBS -j oe
set -e
echo "Activating conda env {conda_env}..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate {conda_env}
cd "{himawari_dir}"
echo "Downloading + cropping {len(slot_list)} slots..."
python -m toolkit.fetch --request "{request_json}"
echo "Done."
""")
    print(f"  Request JSON: {request_json}\n  Slot CSV:     {slot_csv}\n  PBS script:   {pbs_script}")
    print(f"  Run in a terminal:  cd {himawari_dir} && python -m toolkit.fetch --request {request_json}")
    print(f"  Or as a job:        edit project/queue in the PBS script, then  qsub {pbs_script}")
    return {"request_json": request_json, "slot_csv": slot_csv, "pbs_script": pbs_script}


def main():
    parser = argparse.ArgumentParser(description="Batch mode of the notebook download (request JSON from write_batch_request).")
    parser.add_argument("--request", required=True, help="request_<tag>.json written by fetch.write_batch_request")
    arguments = parser.parse_args()
    if not os.path.exists(arguments.request):
        raise FileNotFoundError(f"Request not found: {arguments.request}")
    with open(arguments.request) as json_file:
        request_spec = json.load(json_file)
    print(f"[1/2] Reading slots from {request_spec['slot_csv']}...", flush=True)
    slot_list = hsd.read_slot_csv(request_spec["slot_csv"])
    print(f"  {len(slot_list)} slots for {request_spec['volcano']['name']}, bands {request_spec['band_list']}", flush=True)
    print("[2/2] Downloading + cropping...", flush=True)
    status_table = download_and_crop(slot_list, request_spec["volcano"], request_spec["band_list"],
                                     request_spec["data_dir"], request_spec["run_name"], request_spec["half_width_deg"],
                                     request_spec.get("extra_crop_roots", ()),
                                     n_threads=int(os.environ.get("NCPUS") or 4), allow_many=True)
    n_retryable = sum(1 for row in status_table if row["status"] in ("DOWNLOAD_FAILED", "CROP_PROBLEM", "EXCEPTION"))
    print(f"Done. Crops in {os.path.join(request_spec['data_dir'], request_spec['run_name'], 'crops')}")
    sys.exit(1 if n_retryable else 0)


if __name__ == "__main__":
    main()
