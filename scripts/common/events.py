#!/usr/bin/env python
# Usage:       python events.py --events ../../config/case_study_events.csv --mode geo   --out geo_slots.csv
#              python events.py --events ../../config/case_study_events.csv --mode polar --out polar_windows.csv
#              (or: import events; events.geo_slots(...), events.polar_windows(...))
# Description: Turns the event catalogue (config/case_study_events.csv) into what the
#              downloaders need: for geostationary sensors (Himawari, GK-2A) the union of UTC
#              time slots over all events and volcanoes, following each row's geo_cadence;
#              for polar orbiters and SAR (VIIRS, MODIS, SLSTR, S2, Landsat, S1) the merged
#              date windows per volcano. ONE rule set shared by every sensor downloader.
# Date:        2026-11-19
#
# Window rules (from the CSV header and docs/case_study_events.md):
#   P rows: core window + context window;  S rows and baselines (B): core window only.
# GEO cadence rules (column geo_cadence):
#   10min_24h                    -> every 10 min, all day, on every core day
#   10min_keydays_else_night30   -> 10 min on key_days_utc; other core days as night30_dayhourly
#   night30_dayhourly            -> every 30 min at night + every 60 min by day
#   night30                      -> every 30 min at night only (baselines)
#   P context windows            -> night30_dayhourly (ASSUMPTION, agreed in the 2026-11-19 plan)
# Night for DOWNLOAD selection = solar zenith angle at the summit > 85 deg, i.e. twilight is
# included, so analyses can still apply their own stricter cut (existing configs use >= 95 deg).

import argparse
import csv
import datetime as dt
import math
import os
from collections import defaultdict

# Himawari-9 became JMA's operational satellite at 2022-12-13 (H08 before that date).
HIMAWARI9_START_DATE = dt.date(2022, 12, 13)
# Solar zenith angle (deg) above which a slot counts as "night" for download selection.
NIGHT_MIN_SOLAR_ZENITH_DOWNLOAD_DEG = 85.0
# Native GEO full-disk repeat (min).
GEO_SLOT_INTERVAL_MIN = 10
# Cadence names that may appear in geo_cadence (anything else is an error, not a silent default).
KNOWN_GEO_CADENCES = {"10min_24h", "10min_keydays_else_night30", "night30_dayhourly", "night30"}


def parse_date(text):
    """Parse 'YYYY-MM-DD' -> datetime.date; empty string -> None."""
    return dt.date.fromisoformat(text) if text else None


def load_events(events_csv_path):
    """
    Read the event catalogue, skipping '#' comment lines.

    Input:  events_csv_path (str) - path to config/case_study_events.csv
    Output: list of dicts, one per event row, with dates parsed to datetime.date,
            summit coordinates as float (deg) and key_days as a set of dates.
    """
    if not os.path.exists(events_csv_path):
        raise FileNotFoundError(f"Event catalogue not found: {events_csv_path}")
    with open(events_csv_path, newline="") as csv_file:
        data_lines = [line for line in csv_file if not line.startswith("#")]
    event_list = []
    for row in csv.DictReader(data_lines):
        event = dict(row)
        event["summit_lat_deg"] = float(row["summit_lat_deg"])
        event["summit_lon_deg"] = float(row["summit_lon_deg"])
        event["summit_elev_m"] = float(row["summit_elev_m"])
        for column in ("core_start", "core_end", "context_start", "context_end"):
            event[column] = parse_date(row[column])
        event["key_days"] = {parse_date(day) for day in row["key_days_utc"].split(";") if day}
        if event["geo_cadence"] not in KNOWN_GEO_CADENCES:
            raise ValueError(f"{event['event_id']}: unknown geo_cadence '{event['geo_cadence']}'")
        if event["core_start"] is None or event["core_end"] is None:
            raise ValueError(f"{event['event_id']}: core window missing")
        if (event["context_start"] is None) != (event["context_end"] is None):
            raise ValueError(f"{event['event_id']}: context window needs both start and end")
        event_list.append(event)
    return event_list


def volcano_table(event_list):
    """
    Return {volcano_name: (summit_lat_deg, summit_lon_deg, summit_elev_m)} from the catalogue.
    Raises if one volcano name has different coordinates in different rows (crop positions
    and file names must not depend on row order).
    """
    volcanoes = {}
    for event in event_list:
        position = (event["summit_lat_deg"], event["summit_lon_deg"], event["summit_elev_m"])
        if event["volcano"] in volcanoes and volcanoes[event["volcano"]] != position:
            raise ValueError(f"{event['event_id']}: {event['volcano']} position {position} differs from "
                             f"{volcanoes[event['volcano']]} in an earlier row")
        volcanoes[event["volcano"]] = position
    return volcanoes


def solar_zenith_deg(time_utc, lat_deg, lon_deg):
    """
    Approximate solar zenith angle (deg) from the NOAA low-precision formulas
    (error < ~0.5 deg, ample for choosing day vs night slots; NOT for radiometry).

    Inputs:  time_utc (datetime, UTC), lat_deg / lon_deg (deg, east positive)
    Output:  solar zenith angle in degrees (0 = sun overhead, > 90 = sun below horizon)
    """
    day_of_year = time_utc.timetuple().tm_yday
    hour_utc = time_utc.hour + time_utc.minute / 60.0
    # Fractional year (rad) used by the NOAA series expansions.
    gamma_rad = 2 * math.pi / 365 * (day_of_year - 1 + (hour_utc - 12) / 24)
    equation_of_time_min = 229.18 * (0.000075 + 0.001868 * math.cos(gamma_rad) - 0.032077 * math.sin(gamma_rad)
                                     - 0.014615 * math.cos(2 * gamma_rad) - 0.040849 * math.sin(2 * gamma_rad))
    declination_rad = (0.006918 - 0.399912 * math.cos(gamma_rad) + 0.070257 * math.sin(gamma_rad)
                       - 0.006758 * math.cos(2 * gamma_rad) + 0.000907 * math.sin(2 * gamma_rad)
                       - 0.002697 * math.cos(3 * gamma_rad) + 0.00148 * math.sin(3 * gamma_rad))
    true_solar_time_min = hour_utc * 60 + equation_of_time_min + 4 * lon_deg
    hour_angle_rad = math.radians(true_solar_time_min / 4 - 180)
    lat_rad = math.radians(lat_deg)
    cos_zenith = (math.sin(lat_rad) * math.sin(declination_rad)
                  + math.cos(lat_rad) * math.cos(declination_rad) * math.cos(hour_angle_rad))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def date_range(start_date, end_date):
    """Yield every date from start_date to end_date inclusive."""
    current_date = start_date
    while current_date <= end_date:
        yield current_date
        current_date += dt.timedelta(days=1)


# Ranking so that a slot requested by several events keeps the densest reason.
_CADENCE_RANK = {"day60": 1, "night30": 2, "10min": 3}


def _add_day_slots(slot_table, day, event, mode):
    """
    Add one UTC day's slots for one event to slot_table.

    slot_table: dict {datetime_utc: {"reason": str, "volcanoes": set, "events": set}}
    mode: '10min' (all slots), 'night30_dayhourly', or 'night30'
    """
    lat_deg, lon_deg = event["summit_lat_deg"], event["summit_lon_deg"]
    for minute_of_day in range(0, 1440, GEO_SLOT_INTERVAL_MIN):
        slot_time = dt.datetime.combine(day, dt.time()) + dt.timedelta(minutes=minute_of_day)
        if mode == "10min":
            reason = "10min"
        else:
            # Evaluate the sun at the slot's nominal start; scan time over SE Asia is a few
            # minutes later, which does not matter for a day/night selection.
            is_night = solar_zenith_deg(slot_time, lat_deg, lon_deg) > NIGHT_MIN_SOLAR_ZENITH_DOWNLOAD_DEG
            if is_night and minute_of_day % 30 == 0:
                reason = "night30"
            elif (not is_night) and mode == "night30_dayhourly" and minute_of_day % 60 == 0:
                reason = "day60"
            else:
                continue
        entry = slot_table.setdefault(slot_time, {"reason": reason, "volcanoes": set(), "events": set()})
        if _CADENCE_RANK[reason] > _CADENCE_RANK[entry["reason"]]:
            entry["reason"] = reason
        entry["volcanoes"].add(event["volcano"])
        entry["events"].add(event["event_id"])


def geo_slots(event_list, priorities=("P", "S", "B")):
    """
    Union of geostationary time slots (UTC) over all events of the given priorities.

    Inputs:  event_list from load_events(); priorities = tuple of 'P', 'S', 'B'
    Output:  dict {slot_datetime_utc: {"reason": '10min'|'night30'|'day60',
                                       "volcanoes": set of names, "events": set of IDs}}
    """
    slot_table = {}
    for event in event_list:
        if event["priority"] not in priorities:
            continue
        cadence = event["geo_cadence"]
        # --- Core window, following the row's cadence ---
        for day in date_range(event["core_start"], event["core_end"]):
            if cadence == "10min_24h" or (cadence == "10min_keydays_else_night30" and day in event["key_days"]):
                _add_day_slots(slot_table, day, event, "10min")
            elif cadence == "night30":
                _add_day_slots(slot_table, day, event, "night30")
            else:
                _add_day_slots(slot_table, day, event, "night30_dayhourly")
        # --- Context window (P only): night 30-min + day hourly ---
        if event["priority"] == "P" and event["context_start"] is not None:
            for day in date_range(event["context_start"], event["context_end"]):
                _add_day_slots(slot_table, day, event, "night30_dayhourly")
    return slot_table


def himawari_satellite_for_date(day):
    """Return 'H08' before 2022-12-13 and 'H09' from that date (JMA operational switch)."""
    return "H08" if day < HIMAWARI9_START_DATE else "H09"


def polar_windows(event_list, priorities=("P", "S", "B")):
    """
    Merged date windows per volcano for polar orbiters / SAR (every overpass inside is wanted).

    P rows contribute core + context, S and B rows the core only. Overlapping or touching
    windows of the same volcano are merged.
    Output: dict {volcano: [(start_date, end_date, set_of_event_ids), ...]} sorted by date.
    """
    raw_windows = defaultdict(list)
    for event in event_list:
        if event["priority"] not in priorities:
            continue
        raw_windows[event["volcano"]].append((event["core_start"], event["core_end"], event["event_id"]))
        if event["priority"] == "P" and event["context_start"] is not None:
            raw_windows[event["volcano"]].append((event["context_start"], event["context_end"], event["event_id"]))
    merged_windows = {}
    for volcano, window_list in raw_windows.items():
        window_list.sort()
        merged = []
        for start_date, end_date, event_id in window_list:
            # Merge when this window starts on or before the day after the previous one ends.
            if merged and start_date <= merged[-1][1] + dt.timedelta(days=1):
                merged[-1][1] = max(merged[-1][1], end_date)
                merged[-1][2].add(event_id)
            else:
                merged.append([start_date, end_date, {event_id}])
        merged_windows[volcano] = [tuple(window) for window in merged]
    return merged_windows


def main():
    parser = argparse.ArgumentParser(description="Event catalogue -> GEO slot list or polar date windows.")
    parser.add_argument("--events", required=True, help="config/case_study_events.csv")
    parser.add_argument("--mode", required=True, choices=["geo", "polar"], help="geo = time slots, polar = date windows")
    parser.add_argument("--priorities", default="P,S,B", help="comma list of P,S,B (default all)")
    parser.add_argument("--out", required=True, help="output CSV path")
    arguments = parser.parse_args()
    priorities = tuple(arguments.priorities.split(","))

    # --- Load the catalogue ---
    print(f"[1/3] Loading events from {arguments.events}...")
    event_list = load_events(arguments.events)
    print(f"  Loaded: {len(event_list)} rows, {len(volcano_table(event_list))} volcanoes")

    if os.path.exists(arguments.out):
        raise FileExistsError(f"{arguments.out} exists; remove or rename it first (no silent overwrite)")

    if arguments.mode == "geo":
        # --- Build and write the GEO slot union ---
        print(f"[2/3] Building GEO slot union for priorities {priorities}...")
        slot_table = geo_slots(event_list, priorities)
        print(f"[3/3] Writing {arguments.out}...")
        with open(arguments.out, "w", newline="") as out_file:
            writer = csv.writer(out_file)
            writer.writerow(["slot_utc", "himawari", "reason", "volcanoes", "events"])
            for slot_time in sorted(slot_table):
                entry = slot_table[slot_time]
                writer.writerow([slot_time.strftime("%Y-%m-%dT%H:%M"), himawari_satellite_for_date(slot_time.date()),
                                 entry["reason"], ";".join(sorted(entry["volcanoes"])), ";".join(sorted(entry["events"]))])
        reason_counts = defaultdict(int)
        for entry in slot_table.values():
            reason_counts[entry["reason"]] += 1
        day_count = len({slot_time.date() for slot_time in slot_table})
        h08_count = sum(1 for slot_time in slot_table if slot_time.date() < HIMAWARI9_START_DATE)
        print(f"  {len(slot_table)} slots on {day_count} days: " + ", ".join(f"{k}={v}" for k, v in sorted(reason_counts.items()))
              + f"; H08={h08_count}, H09={len(slot_table) - h08_count}")
    else:
        # --- Build and write the polar windows ---
        print(f"[2/3] Merging polar-orbiter windows for priorities {priorities}...")
        merged_windows = polar_windows(event_list, priorities)
        print(f"[3/3] Writing {arguments.out}...")
        total_days = 0
        with open(arguments.out, "w", newline="") as out_file:
            writer = csv.writer(out_file)
            writer.writerow(["volcano", "start", "end", "n_days", "events"])
            for volcano in sorted(merged_windows):
                for start_date, end_date, event_ids in merged_windows[volcano]:
                    n_days = (end_date - start_date).days + 1
                    total_days += n_days
                    writer.writerow([volcano, start_date, end_date, n_days, ";".join(sorted(event_ids))])
                volcano_days = sum((end - start).days + 1 for start, end, _ in merged_windows[volcano])
                print(f"  {volcano:20s} {len(merged_windows[volcano]):3d} windows, {volcano_days:5d} days")
        print(f"  Total volcano-days: {total_days}")

    print(f"Done. Output saved to {arguments.out}")


if __name__ == "__main__":
    main()
