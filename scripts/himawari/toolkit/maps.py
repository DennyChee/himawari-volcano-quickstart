# Usage:       from toolkit import maps
#              coast = maps.Basemap(data_dir="~/himawari_data")          # Natural Earth 10 m, downloaded once
#              maps.plot_expression(one_scene, "B13 - B15", (-3, 3), "RdBu_r", basemap=coast)
#              maps.plot_rgb(one_scene, scene.RGB_PRESETS["ash"], basemap=coast)
#              png_list = maps.batch_plot(crop_list, "ash", out_dir, basemap=coast); maps.make_gif(png_list, out_gif)
# Description: Map plots for Himawari crops without cartopy: plain longitude/latitude axes (aspect
#              1/cos(lat), fine for a ~1.3 deg box) with a coastline shapefile drawn on top.
#              Single expressions, RGB composites, a default 4-6 panel quicklook, batch PNGs, GIF
#              animation and a summit time series (CSV + plot).
# Date:        2026-12-08

import os
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import requests

from toolkit import scene as sc

# Natural Earth 10 m (public domain). Accuracy is roughly a few hundred metres to ~1 km along complex
# coasts: good enough to spot crop errors of a pixel (2 km), not for sub-pixel geolocation.
NATURAL_EARTH_URLS = {"coastline": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip",
                      "land": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip"}
# Cartopy's cache, if the user already has Natural Earth there (no download needed).
CARTOPY_CACHE_DIR = os.path.expanduser("~/.local/share/cartopy/shapefiles/natural_earth/physical")
FIGURE_DPI = 150


class Basemap:
    """
    Coastline and land polygons from shapefiles (Natural Earth 10 m by default).

    Inputs:  data_dir - where downloaded shapefiles are kept (<data_dir>/basemap/)
             coastline_shp, land_shp - optional own shapefiles (e.g. GSHHG full resolution 'f' level 1,
                                      more accurate than Natural Earth); lon/lat WGS84.
    """

    def __init__(self, data_dir, coastline_shp=None, land_shp=None):
        self.basemap_dir = os.path.join(os.path.abspath(os.path.expanduser(data_dir)), "basemap")
        self.coastline_shp = coastline_shp or self._find_or_download("coastline")
        self.land_shp = land_shp or self._find_or_download("land")
        self._cache = {}

    def _find_or_download(self, kind):
        """Path of ne_10m_<kind>.shp: own basemap dir, cartopy cache, else download the zip once."""
        file_name = f"ne_10m_{kind}.shp"
        for folder in (self.basemap_dir, CARTOPY_CACHE_DIR):
            if os.path.exists(os.path.join(folder, file_name)):
                return os.path.join(folder, file_name)
        os.makedirs(self.basemap_dir, exist_ok=True)
        zip_path = os.path.join(self.basemap_dir, f"ne_10m_{kind}.zip")
        print(f"  Downloading Natural Earth 10 m {kind} (once) to {self.basemap_dir}...")
        response = requests.get(NATURAL_EARTH_URLS[kind], timeout=120)
        response.raise_for_status()
        with open(zip_path, "wb") as zip_file:
            zip_file.write(response.content)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(self.basemap_dir)
        return os.path.join(self.basemap_dir, file_name)

    def read(self, kind, extent_deg):
        """GeoDataFrame of 'coastline' or 'land' features inside extent (lon_min, lon_max, lat_min, lat_max)."""
        import geopandas as gpd
        cache_key = (kind, tuple(round(value, 3) for value in extent_deg))
        if cache_key not in self._cache:
            lon_min, lon_max, lat_min, lat_max = extent_deg
            shapefile = self.coastline_shp if kind == "coastline" else self.land_shp
            self._cache[cache_key] = gpd.read_file(shapefile, bbox=(lon_min, lat_min, lon_max, lat_max))
        return self._cache[cache_key]

    def draw_coastline(self, ax, extent_deg, color="cyan", linewidth=0.7):
        """Draw coastlines on ax (lon/lat axes) without changing the axis limits."""
        coastline = self.read("coastline", extent_deg)
        if len(coastline):
            coastline.plot(ax=ax, color=color, linewidth=linewidth)
        ax.set_xlim(extent_deg[0], extent_deg[1])
        ax.set_ylim(extent_deg[2], extent_deg[3])


def scene_extent(one_scene):
    """(lon_min, lon_max, lat_min, lat_max) of the 0.02 deg grid, at pixel edges."""
    half_step = sc.R21_GRID_STEP_DEG / 2
    return (one_scene.lon_deg.min() - half_step, one_scene.lon_deg.max() + half_step,
            one_scene.lat_deg.min() - half_step, one_scene.lat_deg.max() + half_step)


def _format_map_axes(ax, summit_lat_deg):
    """Lon/lat labels and an aspect that keeps km roughly square at this latitude."""
    ax.set_aspect(1.0 / np.cos(np.radians(summit_lat_deg)))
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")


def _mark_summit(ax, one_scene, color="lime"):
    """Small open triangle at the summit (does not hide the pixels underneath)."""
    ax.plot(one_scene.summit[1], one_scene.summit[0], marker="^", markersize=7, markerfacecolor="none",
            markeredgecolor=color, markeredgewidth=1.2, linestyle="none", label="summit")


def scene_title(one_scene, what):
    """Short title: what, nominal slot, satellite, summit scan time and day/night."""
    solar_zenith_deg = sc.summit_solar_zenith(one_scene)
    light = "night" if solar_zenith_deg >= 95 else "day" if solar_zenith_deg <= 85 else "twilight"
    scan_text = one_scene.scan_utc.strftime("%H:%M:%S") if one_scene.scan_utc else "?"
    return (f"{one_scene.attributes['volcano']}  {what}\n{one_scene.slot_utc:%Y-%m-%d %H:%M} UTC slot "
            f"({one_scene.attributes['satellite']}, summit scanned {scan_text}, {light}, SZA {solar_zenith_deg:.0f} deg)")


def plot_expression(one_scene, expression, value_range=None, cmap="gray_r", label=None, basemap=None, ax=None,
                    title=None, show_summit=True):
    """
    Map of one band expression on the 0.02 deg grid with colorbar, coastline and summit marker.

    Inputs:  expression - e.g. 'B13', 'B13 - B15', '(B07 - B14) / 2'
             value_range - (vmin, vmax) in the expression's units (default: 2nd-98th percentile)
             cmap, label - colormap and colorbar label (units!)
    Output:  the matplotlib Axes
    """
    values = sc.evaluate(one_scene, expression)
    if value_range is None:
        value_range = tuple(np.nanpercentile(values, [2, 98])) if np.isfinite(values).any() else (0, 1)
    if ax is None:
        _figure, ax = plt.subplots(figsize=(6.5, 6))
    extent = scene_extent(one_scene)
    image = ax.imshow(values, extent=extent, origin="upper", cmap=cmap, vmin=value_range[0], vmax=value_range[1],
                      interpolation="nearest")
    plt.colorbar(image, ax=ax, shrink=0.8, label=label or f"{expression} ({sc.expression_units(expression)})")
    if basemap is not None:
        basemap.draw_coastline(ax, extent)
    if show_summit:
        _mark_summit(ax, one_scene)
    _format_map_axes(ax, one_scene.summit[0])
    ax.set_title(title or scene_title(one_scene, expression), fontsize=9)
    return ax


def plot_rgb(one_scene, recipe, basemap=None, ax=None, title=None, show_summit=True):
    """RGB composite map from a recipe dict (see scene.RGB_PRESETS for the format). Output: Axes."""
    rgb = sc.make_rgb(one_scene, recipe)
    if ax is None:
        _figure, ax = plt.subplots(figsize=(6.5, 6))
    extent = scene_extent(one_scene)
    ax.imshow(np.nan_to_num(rgb, nan=0.0), extent=extent, origin="upper", interpolation="nearest")
    if basemap is not None:
        basemap.draw_coastline(ax, extent, color="white")
    if show_summit:
        _mark_summit(ax, one_scene, color="white")
    _format_map_axes(ax, one_scene.summit[0])
    ax.set_title(title or scene_title(one_scene, recipe.get("name", "RGB")), fontsize=9)
    # RGBs have no single colorbar: print the recipe under the map instead.
    recipe_text = "   ".join(f"{channel}: {recipe[channel]['expr']} [{recipe[channel]['range'][0]:g}, "
                             f"{recipe[channel]['range'][1]:g}] g={recipe[channel].get('gamma', 1):g}"
                             for channel in "RGB")
    ax.text(0.0, -0.13, recipe_text, transform=ax.transAxes, fontsize=7, va="top")
    return ax


def default_quicklook(one_scene, basemap=None, out_png=None):
    """
    Default panels: B13, B07, B07-B14 (hotspot), B13-B15 (split window), plus true colour and Ash RGB
    by day (or Night Microphysics by night) when the bands are in the crop. Output: Figure.
    """
    panel_list = [("expr", "B13"), ("expr", "B07"), ("expr", "hotspot_btd"), ("expr", "split_window")]
    is_day = sc.summit_solar_zenith(one_scene) <= 85
    panel_list.append(("rgb", "true_color" if is_day else "night_microphysics"))
    panel_list.append(("rgb", "ash"))
    available = [(kind, name) for kind, name in panel_list
                 if set(sc.recipe_bands(sc.RGB_PRESETS[name]) if kind == "rgb"
                        else sc.bands_in_expression(sc.DEFAULT_EXPRESSIONS[name][0])) <= set(one_scene)]
    n_cols = 3 if len(available) > 4 else 2
    n_rows = int(np.ceil(len(available) / n_cols))
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 5.0 * n_rows), squeeze=False)
    for ax, (kind, name) in zip(axes.flat, available):
        if kind == "expr":
            expression, value_range, cmap, label = sc.DEFAULT_EXPRESSIONS[name]
            plot_expression(one_scene, expression, value_range, cmap, label, basemap=basemap, ax=ax, title=label)
        else:
            plot_rgb(one_scene, sc.RGB_PRESETS[name], basemap=basemap, ax=ax, title=sc.RGB_PRESETS[name]["name"])
    for ax in list(axes.flat)[len(available):]:
        ax.set_visible(False)
    figure.suptitle(scene_title(one_scene, "default quicklook"), fontsize=10)
    figure.tight_layout()
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        figure.savefig(out_png, dpi=FIGURE_DPI)
    return figure


def batch_plot(crop_list, what, out_dir, value_range=None, cmap="gray_r", label=None, basemap=None):
    """
    One PNG per crop for an RGB preset name, an RGB recipe dict, a DEFAULT_EXPRESSIONS key or any
    expression text. Crops that lack a needed band (e.g. B01 at night) are skipped with a note.
    Output: list of PNG paths (time order).
    """
    if isinstance(what, dict) or what in sc.RGB_PRESETS:
        recipe = what if isinstance(what, dict) else sc.RGB_PRESETS[what]
        needed, tag = sc.recipe_bands(recipe), recipe.get("name", "rgb").split(" (")[0]
    else:
        if what in sc.DEFAULT_EXPRESSIONS:
            what, value_range, cmap, label = sc.DEFAULT_EXPRESSIONS[what]
        recipe, needed, tag = None, sc.bands_in_expression(what), what
    file_tag = "".join(character if character.isalnum() else "_" for character in tag).strip("_").lower()
    os.makedirs(out_dir, exist_ok=True)
    # Do NOT switch the matplotlib backend here: it would stop plt.show() in the rest of a notebook.
    # Each frame is closed after saving, so nothing is displayed or kept in memory.
    png_list = []
    for crop_index, crop_path in enumerate(sorted(crop_list, key=os.path.basename), start=1):
        try:
            one_scene = sc.load_scene(crop_path, bands=needed)
        except KeyError as error:
            print(f"  skip {os.path.basename(crop_path)}: {error}")
            continue
        figure, ax = plt.subplots(figsize=(6.5, 6.2))
        if recipe is not None:
            plot_rgb(one_scene, recipe, basemap=basemap, ax=ax)
        else:
            if value_range is None:
                raise ValueError("give value_range=(vmin, vmax) for batch plots so all frames share one colour scale")
            plot_expression(one_scene, what, value_range, cmap, label, basemap=basemap, ax=ax)
        figure.tight_layout()
        volcano_file_tag = one_scene.attributes["volcano"].lower().replace(" ", "_").replace("-", "_")
        png_path = os.path.join(out_dir, f"{volcano_file_tag}_{one_scene.slot_utc:%Y%m%d_%H%M}_{file_tag}.png")
        figure.savefig(png_path, dpi=FIGURE_DPI)
        plt.close(figure)
        png_list.append(png_path)
        if crop_index % 10 == 0:
            print(f"  {crop_index}/{len(crop_list)} frames")
    print(f"  {len(png_list)} PNGs in {out_dir}")
    return png_list


def make_gif(png_list, out_gif, seconds_per_frame=0.5):
    """Animated GIF from PNG frames (Pillow). Output: out_gif path."""
    from PIL import Image
    if not png_list:
        raise ValueError("no frames")
    frames = [Image.open(png_path).convert("P", palette=Image.ADAPTIVE) for png_path in png_list]
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=int(seconds_per_frame * 1000), loop=0)
    print(f"  GIF: {out_gif} ({len(frames)} frames)")
    return out_gif


def summit_time_series(crop_list, expression, out_csv, summit_radius_km=3.0, ring_inner_km=10.0, ring_outer_km=30.0):
    """
    Summit/ring statistics of an expression for every crop -> pandas DataFrame, saved as CSV.
    Columns: slot_utc, scan_utc, satellite, summit_sza_deg, summit_max, summit_mean, ring_median,
    ring_mad, summit_excess, n_summit_px, n_ring_px (units = the expression's).
    """
    import pandas as pd
    needed = sc.bands_in_expression(expression)
    row_list = []
    for crop_path in sorted(crop_list, key=os.path.basename):
        try:
            one_scene = sc.load_scene(crop_path, bands=needed)
        except KeyError as error:
            print(f"  skip {os.path.basename(crop_path)}: {error}")
            continue
        stats = sc.summit_ring_stats(one_scene, expression, summit_radius_km, ring_inner_km, ring_outer_km)
        row_list.append({"slot_utc": one_scene.slot_utc, "scan_utc": one_scene.scan_utc,
                         "satellite": one_scene.attributes["satellite"],
                         "summit_sza_deg": round(sc.summit_solar_zenith(one_scene), 1), **stats})
    table = pd.DataFrame(row_list)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    table.to_csv(out_csv, index=False, float_format="%.3f")
    print(f"  {len(table)} rows -> {out_csv}")
    return table


def plot_time_series(table, expression, out_png=None, units="K"):
    """Summit max and ring median (+/- MAD) through time; night slots (SZA >= 95 deg) filled, day open."""
    figure, ax = plt.subplots(figsize=(10, 4))
    is_night = table["summit_sza_deg"] >= 95
    ax.fill_between(table["scan_utc"], table["ring_median"] - table["ring_mad"], table["ring_median"] + table["ring_mad"],
                    color="0.85", label="ring median +/- MAD (background)")
    ax.plot(table["scan_utc"], table["ring_median"], color="0.5", linewidth=1)
    ax.plot(table["scan_utc"][is_night], table["summit_max"][is_night], "o", color="tab:red", markersize=4,
            label="summit max, night")
    ax.plot(table["scan_utc"][~is_night], table["summit_max"][~is_night], "o", markerfacecolor="none",
            color="tab:red", markersize=4, label="summit max, day/twilight (sunlit slopes bias it)")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel(f"{expression} ({units})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    figure.autofmt_xdate()
    figure.tight_layout()
    if out_png:
        figure.savefig(out_png, dpi=FIGURE_DPI)
    return figure
