# Usage:       from toolkit import scene
#              one_scene = scene.load_scene(crop_path)                       # all bands on a 0.02 deg grid
#              btd_K = scene.evaluate(one_scene, "B13 - B15")                # band arithmetic (safe parser)
#              rgb = scene.make_rgb(one_scene, scene.RGB_PRESETS["ash"])     # (rows, cols, 3) in 0-1
# Description: Load a Himawari HSD crop, evaluate band expressions written as text, and build RGB
#              composites from three expressions (each with its own range and gamma).
# Date:        2026-12-08
#
# Units on the loaded grid:
#   B07-B16  brightness temperature (K)
#   B01-B06  reflectance factor 0-1 = JMA albedo, corrected to 1 AU Earth-Sun distance (x d^2), NOT
#            divided by cos(solar zenith) (scripts/himawari/common/hsd_as_r21.py)
# Grid: regular 0.02 deg lat/lon (the JMA R21 grid); 0.5/1 km bands are block-averaged to 2 km first,
#       so the 0.5 km detail of B03 is lost here (use load_native_band for that).

import ast
import datetime as dt
import operator
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import hsd_as_r21  # noqa: E402

R21_GRID_STEP_DEG = hsd_as_r21.R21_GRID_STEP_DEG


class Scene(dict):
    """
    One crop on the 0.02 deg grid: a dict of band arrays ('B01'..'B16', 2-D) plus
    .lat_deg / .lon_deg (1-D, pixel centres, lat north->south), .slot_utc (nominal),
    .scan_utc (summit scan time), .attributes (crop global attributes), .summit (lat, lon, elev_m),
    .solar_zenith_deg (2-D), .path.
    """


def load_scene(crop_path, bands=None, half_width_deg=None):
    """
    Read a crop onto the regular 0.02 deg grid.

    Inputs:  crop_path - HSD crop NetCDF
             bands - list like ['B07', 'B13'] (default: every band in the crop)
             half_width_deg - half width of the grid (deg; default: the crop's own half width - 0.02)
    Output:  Scene (see class docstring)
    """
    if not os.path.exists(crop_path):
        raise FileNotFoundError(f"Crop not found: {crop_path}")
    from netCDF4 import Dataset
    with Dataset(crop_path) as dataset:
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
    bands_in_crop = attributes["bands"].split(",")
    bands = bands_in_crop if bands is None else list(bands)
    missing = [band for band in bands if band not in bands_in_crop]
    if missing:
        raise KeyError(f"{os.path.basename(crop_path)} has no {missing} (bands: {attributes['bands']}; "
                       f"band set {attributes.get('band_set')}: B01-B04 are not fetched at night)")
    if half_width_deg is None:
        half_width_deg = float(attributes["crop_half_width_deg"]) - R21_GRID_STEP_DEG
    half_width_px = int(np.floor(half_width_deg / R21_GRID_STEP_DEG))
    variable_names = [hsd_as_r21.BAND_TO_R21_NAME[band] for band in bands] + ["SOZ"]
    grid = hsd_as_r21.read_hsd_crop_as_r21(crop_path, variable_names, half_width_px=half_width_px)
    one_scene = Scene({band: grid[hsd_as_r21.BAND_TO_R21_NAME[band]] for band in bands})
    one_scene.lat_deg = grid["latitude_deg"]
    one_scene.lon_deg = grid["longitude_deg"]
    one_scene.solar_zenith_deg = grid["SOZ"]
    one_scene.attributes = attributes
    one_scene.slot_utc = dt.datetime.fromisoformat(attributes["nominal_slot_utc"])
    one_scene.scan_utc = grid["observation_time_utc"]
    one_scene.summit = (float(attributes["summit_lat_deg"]), float(attributes["summit_lon_deg"]),
                        float(attributes["summit_elev_m"]))
    one_scene.path = crop_path
    return one_scene


def summit_solar_zenith(one_scene):
    """Solar zenith angle (deg) at the grid node nearest the summit."""
    row = int(np.argmin(np.abs(one_scene.lat_deg - one_scene.summit[0])))
    col = int(np.argmin(np.abs(one_scene.lon_deg - one_scene.summit[1])))
    return float(one_scene.solar_zenith_deg[row, col])


def load_native_band(crop_path, band):
    """
    One band at its native resolution (0.5 / 1 / 2 km fixed grid, no regridding).
    Output:  (values 2-D, latitude_deg 2-D, longitude_deg 2-D, resolution group name);
             values in K (B07-B16) or reflectance % WITHOUT the Earth-Sun correction (B01-B06, as stored).
    """
    from netCDF4 import Dataset
    if not os.path.exists(crop_path):
        raise FileNotFoundError(f"Crop not found: {crop_path}")
    with Dataset(crop_path) as dataset:
        band_data = hsd_as_r21._read_group(dataset, band)
    if band_data is None:
        raise KeyError(f"{band} not in {os.path.basename(crop_path)}")
    values, latitude_deg, longitude_deg, _x_m, _y_m, group_name = band_data
    return values, latitude_deg, longitude_deg, group_name


# --- Safe band-expression evaluator -----------------------------------------------------------
# Text like "B13 - B15" or "(B07 - B14) / 2" is parsed with Python's ast module and only band
# names, numbers, + - * / **, unary minus, brackets and a few functions are allowed. Nothing is
# passed to eval(), so a shared notebook cannot run arbitrary code through an expression.
_BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                     ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY_OPERATORS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
# np.minimum / np.maximum propagate NaN (a masked input gives a masked output).
_FUNCTIONS = {"abs": np.abs, "sqrt": np.sqrt, "log": np.log, "minimum": np.minimum, "maximum": np.maximum,
              "clip": np.clip}


def bands_in_expression(expression):
    """Sorted list of band names (B01..B16) used in an expression, e.g. 'B13 - B15' -> ['B13', 'B15']."""
    tree = ast.parse(expression, mode="eval")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} - set(_FUNCTIONS)
    bad = [name for name in names if not (len(name) == 3 and name[0] == "B" and name[1:].isdigit()
                                          and 1 <= int(name[1:]) <= 16)]
    if bad:
        raise ValueError(f"unknown names {bad} in {expression!r}; use B01..B16 and {sorted(_FUNCTIONS)}")
    return sorted(names)


def evaluate(one_scene, expression):
    """
    Evaluate a band expression on a Scene; returns a float 2-D array (NaN where any input is NaN).
    Units follow the arithmetic: e.g. B13 - B15 in K; mixing reflectance and K is allowed but rarely meaningful.
    """
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in one_scene:
                raise KeyError(f"{node.id} not loaded in this scene (bands: {sorted(one_scene)})")
            return one_scene[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](visit(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
                and not node.keywords):
            return _FUNCTIONS[node.func.id](*[visit(argument) for argument in node.args])
        raise ValueError(f"not allowed in a band expression: {ast.dump(node)[:80]}")

    bands_in_expression(expression)  # validates names first
    with np.errstate(divide="ignore", invalid="ignore"):
        result = visit(ast.parse(expression, mode="eval"))
    return np.broadcast_to(np.asarray(result, dtype=float), one_scene[next(iter(one_scene))].shape).copy()


# --- RGB recipes ------------------------------------------------------------------------------
# A recipe is a plain dict: for each of R, G, B an expression, a display range (min, max) in the
# expression's units, and a gamma. Channel value = clip((x - min) / (max - min), 0, 1) ** (1 / gamma)
# (satpy's 'crude' stretch followed by its gamma convention).
#
# Sources of the presets (checked 2026-12-08 in the installed satpy 0.59: etc/composites/ahi.yaml for
# the band combinations, etc/enhancements/generic.yaml and ahi.yaml for the ranges; these follow the
# EUMETSAT/JMA RGB conventions). The JMA RGB guide may differ slightly; adjust ranges if needed.
RGB_PRESETS = {
    "ash": {
        "name": "Ash RGB (satpy AHI 'ash')",
        "R": {"expr": "B15 - B13", "range": (-4.0, 2.0), "gamma": 1.0},
        "G": {"expr": "B14 - B11", "range": (-4.0, 5.0), "gamma": 1.0},
        "B": {"expr": "B13", "range": (243.0, 303.0), "gamma": 1.0},
        "note": "Ash/SO2-rich cloud red-magenta; thick ice cloud dark red-brown. Tropical water vapour weakens "
                "the B15-B13 ash signal (thin ash may look like normal cloud).",
    },
    "night_microphysics": {
        "name": "Night Microphysics RGB (satpy AHI 'night_microphysics')",
        "R": {"expr": "B15 - B13", "range": (-4.0, 2.0), "gamma": 1.0},
        "G": {"expr": "B14 - B07", "range": (0.0, 10.0), "gamma": 1.0},
        "B": {"expr": "B13", "range": (243.0, 293.0), "gamma": 1.0},
        "note": "Night only (B07 has reflected sunlight by day). Hot spots appear dark in G (B07 > B14). "
                "Bands and ranges exactly as satpy 0.59 (AHI composite uses B14 - B07; generic EUMETSAT ranges).",
    },
    "night_microphysics_tropical": {
        "name": "Night Microphysics RGB, tropical (satpy AHI 'night_microphysics_tropical')",
        "R": {"expr": "B15 - B13", "range": (-7.1, 2.4), "gamma": 1.0},
        "G": {"expr": "B13 - B07", "range": (-2.9, 1.1), "gamma": 1.0},
        "B": {"expr": "B13", "range": (273.0, 300.0), "gamma": 1.0},
        "note": "Tuned for warm tropical scenes (satpy AHI enhancement values). Night only.",
    },
    "true_color": {
        "name": "True colour (B03 / B02 / B01), display stretch of this toolkit",
        "R": {"expr": "B03", "range": (0.0, 1.0), "gamma": 2.0},
        "G": {"expr": "B02", "range": (0.0, 1.0), "gamma": 2.0},
        "B": {"expr": "B01", "range": (0.0, 1.0), "gamma": 2.0},
        "note": "Day only. No green-band correction and no Rayleigh correction (looks bluish/hazy); quicklook only.",
    },
    "natural_color": {
        "name": "Natural colour (B05 / B04 / B03), display stretch of this toolkit",
        "R": {"expr": "B05", "range": (0.0, 1.0), "gamma": 1.6},
        "G": {"expr": "B04", "range": (0.0, 1.0), "gamma": 1.6},
        "B": {"expr": "B03", "range": (0.0, 1.0), "gamma": 1.6},
        "note": "Day only. Vegetation green, bare ground/ash deposits brown, ice cloud cyan, water cloud white.",
    },
    "night_hotspot": {
        "name": "Night hotspot RGB (this toolkit's own recipe, NOT an operational standard)",
        "R": {"expr": "B07 - B14", "range": (0.0, 30.0), "gamma": 1.0},
        "G": {"expr": "B07", "range": (270.0, 330.0), "gamma": 1.0},
        "B": {"expr": "B13", "range": (243.0, 303.0), "gamma": 1.0},
        "note": "Night only. Hot source = bright red-yellow (B07 >> B14). B07 saturates near 400 K over strong lava.",
    },
}

# Single-expression defaults: (expression, display range, colormap, label).
DEFAULT_EXPRESSIONS = {
    "B13": ("B13", (200.0, 310.0), "gray_r", "B13 10.4 um BT (K)"),
    "B07": ("B07", (270.0, 340.0), "inferno", "B07 3.9 um BT (K)"),
    "hotspot_btd": ("B07 - B14", (-5.0, 30.0), "inferno", "B07 - B14 (K): hotspot index (night)"),
    "split_window": ("B13 - B15", (-3.0, 3.0), "RdBu_r", "B13 - B15 (K): split window (negative = possible ash)"),
    "so2_b11_b13": ("B11 - B13", (-6.0, 2.0), "RdBu_r", "B11 - B13 (K): 8.6 um SO2 absorption (negative)"),
    "so2_b10_b09": ("B10 - B09", (-15.0, 15.0), "RdBu_r", "B10 - B09 (K): 7.3 um SO2 test (negative)"),
}


def expression_units(expression):
    """'K' if the expression uses only B07-B16, 'reflectance 0-1' if only B01-B06, else 'mixed units'."""
    band_numbers = [int(band[1:]) for band in bands_in_expression(expression)]
    if all(number >= 7 for number in band_numbers):
        return "K"
    if all(number <= 6 for number in band_numbers):
        return "reflectance 0-1"
    return "mixed units"


def recipe_bands(recipe):
    """All bands an RGB recipe needs."""
    return sorted({band for channel in "RGB" for band in bands_in_expression(recipe[channel]["expr"])})


def make_rgb(one_scene, recipe):
    """
    Build an RGB image (rows, cols, 3) in 0-1 from a recipe; pixels with any NaN channel are set to
    NaN (shown blank). Output also as .channels_raw dict (unstretched expression values) for inspection.
    """
    channel_list = []
    for channel in "RGB":
        spec = recipe[channel]
        values = evaluate(one_scene, spec["expr"])
        low, high = spec["range"]
        if high == low:
            raise ValueError(f"{channel}: range min == max")
        with np.errstate(invalid="ignore"):
            scaled = np.clip((values - low) / (high - low), 0.0, 1.0) ** (1.0 / float(spec.get("gamma", 1.0)))
        channel_list.append(scaled)
    rgb = np.dstack(channel_list)
    rgb[~np.isfinite(rgb).all(axis=2)] = np.nan
    return rgb


def apparent_summit_offset_km(summit_lat_deg, summit_lon_deg, summit_elev_m):
    """
    (east_km, north_km) shift of the summit's APPARENT position on the uncorrected (no parallax)
    Himawari grid: elevation x tan(view zenith angle), directed away from the sub-satellite point
    (0 N, 140.7 E). Local flat-Earth direction; first order, fine for a few km.
    """
    earth_radius_km, orbit_radius_km, sub_lon_deg = 6371.0, 42164.0, 140.7
    cos_central = np.cos(np.radians(summit_lat_deg)) * np.cos(np.radians(summit_lon_deg - sub_lon_deg))
    central_rad = np.arccos(cos_central)
    distance_km = np.sqrt(earth_radius_km ** 2 + orbit_radius_km ** 2 - 2 * earth_radius_km * orbit_radius_km * cos_central)
    view_zenith_rad = np.arcsin(orbit_radius_km * np.sin(central_rad) / distance_km)
    shift_km = summit_elev_m / 1000.0 * np.tan(view_zenith_rad)
    away_east_km = (summit_lon_deg - sub_lon_deg) * 111.32 * np.cos(np.radians(summit_lat_deg))
    away_north_km = summit_lat_deg * 111.32
    norm_km = np.hypot(away_east_km, away_north_km)
    if norm_km == 0:
        return 0.0, 0.0
    return float(shift_km * away_east_km / norm_km), float(shift_km * away_north_km / norm_km)


def summit_ring_stats(one_scene, expression, summit_radius_km=3.0, ring_inner_km=10.0, ring_outer_km=30.0,
                      correct_parallax=True):
    """
    Summit and background statistics of an expression (for time series).
    The summit disc is centred on the summit's APPARENT position (shifted by elevation x tan(VZA) away
    from the sub-satellite point, ~3 km at Marapi/Semeru) unless correct_parallax=False; otherwise the
    real hot pixel can fall outside a 3 km disc. The ring stays centred on the catalogue summit.
    The ring mixes land and sea where the coast is near (e.g. Awu, Ruang): summit_excess then includes
    a land/sea temperature difference, not only volcanic heat.

    Output:  dict with summit_max (max within summit_radius_km of the summit), summit_mean, ring_median
             (median of the annulus ring_inner_km - ring_outer_km), ring_mad (median absolute deviation),
             summit_excess = summit_max - ring_median, n_summit_px, n_ring_px. Units = the expression's.
    Distances use a local flat-Earth approximation (fine within ~100 km).
    """
    values = evaluate(one_scene, expression)
    lon_grid, lat_grid = np.meshgrid(one_scene.lon_deg, one_scene.lat_deg)
    summit_lat_deg, summit_lon_deg, _elev_m = one_scene.summit
    north_km = (lat_grid - summit_lat_deg) * 111.32
    east_km = (lon_grid - summit_lon_deg) * 111.32 * np.cos(np.radians(summit_lat_deg))
    distance_km = np.hypot(north_km, east_km)
    shift_east_km, shift_north_km = (apparent_summit_offset_km(*one_scene.summit) if correct_parallax else (0.0, 0.0))
    summit_distance_km = np.hypot(north_km - shift_north_km, east_km - shift_east_km)
    summit_values = values[(summit_distance_km <= summit_radius_km) & np.isfinite(values)]
    ring_values = values[(distance_km >= ring_inner_km) & (distance_km <= ring_outer_km) & np.isfinite(values)]
    ring_median = float(np.median(ring_values)) if ring_values.size else np.nan
    summit_max = float(np.max(summit_values)) if summit_values.size else np.nan
    return {"summit_max": summit_max,
            "summit_mean": float(np.mean(summit_values)) if summit_values.size else np.nan,
            "ring_median": ring_median,
            "ring_mad": float(np.median(np.abs(ring_values - ring_median))) if ring_values.size else np.nan,
            "summit_excess": summit_max - ring_median, "n_summit_px": int(summit_values.size),
            "n_ring_px": int(ring_values.size)}
