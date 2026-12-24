"""Nature / Science / Cell (NSC) Publication Visual Engine for V2 Flagship Figures.

Enforces strict Nature Water production typography, NPG low-saturation color palettes,
Crameri-inspired continuous/diverging/bivariate colormaps, Robinson raster map styling,
and automated text bounding-box collision checks.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

# Double-column Nature Water full width (180 mm = 7.087 in) & single-column (89 mm = 3.504 in)
FULL_WIDTH_IN = 7.087
SINGLE_WIDTH_IN = 3.504

# NPG low-saturation academic categorical palette
NPG = {
    "navy": "#3C5488",
    "teal": "#00A087",
    "red": "#E64B35",
    "cyan": "#4DBBD5",
    "salmon": "#F39B7F",
    "slate": "#8491B4",
    "olive": "#91D1C2",
    "ochre": "#B09C85",
    "dark": "#263238",
    "grey": "#7F8C8D",
}

SSP_NPG = {
    "Baseline": "#263238",
    "SSP1-2.6": "#00A087",
    "SSP2-4.5": "#3C5488",
    "SSP3-7.0": "#F39B7F",
    "SSP5-8.5": "#E64B35",
}

# Custom NSC Scientific Colormaps
CMAP_CH4 = LinearSegmentedColormap.from_list(
    "nsc_ch4_lajolla",
    ["#FFF7BC", "#FEE391", "#FEC44F", "#FE9929", "#EC7014", "#CC4C02", "#993404", "#662506"],
    N=256,
)
CMAP_WATER = LinearSegmentedColormap.from_list(
    "nsc_bluewater",
    ["#E0F3DB", "#CCEBC5", "#A8DDB5", "#7BCCC4", "#4EB3D3", "#2B8CBE", "#0868AC", "#084081"],
    N=256,
)
CMAP_TRAP = LinearSegmentedColormap.from_list(
    "nsc_grid_trap",
    ["#2166AC", "#4393C3", "#92C5DE", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#F4A582", "#D6604D", "#B2182B"],
    N=256,
)
CMAP_MIT = LinearSegmentedColormap.from_list(
    "nsc_mitigation",
    ["#F7FCF5", "#C7E9C0", "#74C476", "#31A354", "#006D2C", "#00441B"],
    N=256,
)

# 3x3 Bivariate Choropleth Palette: rows = CH4 intensity (0=low..2=high), cols = Blue-Water Evap (0=low..2=high)
BIVARIATE_3X3 = np.array(
    [
        ["#E8E8E8", "#A6D9E2", "#3B9AB2"],  # Low CH4: Low -> High Blue Water
        ["#E4B4B4", "#A49EB8", "#4B6B9A"],  # Med CH4: Low -> High Blue Water
        ["#C85A5A", "#8B4268", "#3B1E4A"],  # High CH4: Low -> High Blue Water (Double-Penalty Plum)
    ]
)


def apply_nsc_rcparams() -> None:
    """Configure global Matplotlib parameters strictly matching Nature Water specifications."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 6.5,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.0,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "legend.fontsize": 6.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.5,
            "axes.edgecolor": "#222222",
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.35,
            "ytick.minor.width": 0.35,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.1,
            "patch.linewidth": 0.5,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "figure.dpi": 400,
        }
    )


def despine(ax: plt.Axes, left: bool = False, bottom: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def add_panel_label(ax: plt.Axes, letter: str, dx: float = -0.10, dy: float = 1.06) -> None:
    """Place lowercase bold 8.5 pt panel label in outer upper-left corner (NO banner titles)."""
    ax.text(
        dx,
        dy,
        letter.lower(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color="#111111",
        va="bottom",
        ha="left",
    )


# Polar-cropped high-efficiency land extents (zero Antarctica/Arctic dead space)
EXTENT_OVERVIEW_NO_POLES = [-128.0, 156.0, -50.0, 64.0]
EXTENT_LAND_GLOBAL = [-120.0, 152.0, -42.0, 58.0]
EXTENT_WATER_ACTIVE = [-115.0, 150.0, -38.0, 54.0]
EXTENT_PAN_ASIA_AFRICA = [28.0, 135.0, -10.0, 45.0]
EXTENT_ASIA_CORE = [68.0, 135.0, -5.0, 46.0]


def draw_scalebar(ax: plt.Axes, lon_right: float, lat_bot: float, length_km: float = 200.0) -> None:
    """Draw a crisp Nature-style geographic micro-scalebar in bottom-right corner of a PlateCarree map."""
    deg_per_km = 1.0 / (111.32 * max(np.cos(np.deg2rad(lat_bot)), 0.25))
    dlon = length_km * deg_per_km
    x0 = lon_right - dlon
    ax.plot([x0, lon_right], [lat_bot, lat_bot], color="white", lw=2.6, transform=ccrs.PlateCarree(), zorder=8, solid_capstyle="butt", gid="pointer")
    ax.plot([x0, lon_right], [lat_bot, lat_bot], color="#111111", lw=1.1, transform=ccrs.PlateCarree(), zorder=9, solid_capstyle="butt", gid="pointer")
    ax.text(
        0.5 * (x0 + lon_right),
        lat_bot + 0.16,
        f"{int(length_km)} km",
        ha="center",
        va="bottom",
        fontsize=4.2,
        fontweight="bold",
        color="#111111",
        transform=ccrs.PlateCarree(),
        zorder=10,
        bbox={"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.80},
    )


def style_nsc_map(
    ax: plt.Axes,
    is_global: bool = True,
    extent: list[float] | None = None,
    detail: str = "110m",
    add_rivers: bool = False,
    fit_box: bool = False,
) -> None:
    """Apply clean NSC cartographic base: white ocean, #F3F4F5 land, 0.3 pt #6E6E6E coastlines.
    Supports high-resolution '50m' / '10m' Natural Earth features, polar-cropped extents, and fit_box alignment."""
    ax.set_facecolor("#FFFFFF")
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    elif is_global:
        ax.set_global()
    if fit_box:
        ax.set_aspect("auto")
    if detail in ("50m", "10m"):
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", detail, facecolor="#FFFFFF", edgecolor="none"), zorder=0)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", detail, facecolor="#F3F4F5", edgecolor="none"), zorder=1)
        ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", detail, facecolor="none", edgecolor="#5E5E5E", linewidth=0.36), zorder=4)
        ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", detail, facecolor="none", edgecolor="#B5BABF", linewidth=0.24), zorder=4)
        if add_rivers:
            ax.add_feature(
                cfeature.NaturalEarthFeature("physical", "rivers_lake_centerlines", detail, facecolor="none", edgecolor="#4A90C2", linewidth=0.40),
                zorder=3,
            )
    else:
        ax.add_feature(cfeature.OCEAN, facecolor="#FFFFFF", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.LAND, facecolor="#F3F4F5", edgecolor="none", zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.28, edgecolor="#6E6E6E", zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.20, edgecolor="#B8BDC2", zorder=4)
        if add_rivers:
            ax.add_feature(cfeature.RIVERS, linewidth=0.38, edgecolor="#4A90C2", zorder=3)
    if "geo" in ax.spines:
        ax.spines["geo"].set_linewidth(0.42)
        ax.spines["geo"].set_edgecolor("#7A8086")


def _segment_intersects_bbox(x0: float, y0: float, x1: float, y1: float, bb: mpl.transforms.Bbox) -> bool:
    """Exact Liang-Barsky / Cohen-Sutherland line-segment vs axis-aligned rectangle intersection."""
    # Shrink bbox slightly (2 px) so boundary tangent touches don't trigger false positives
    rx0, ry0, rx1, ry1 = bb.x0 + 2.0, bb.y0 + 2.0, bb.x1 - 2.0, bb.y1 - 2.0
    if rx1 <= rx0 or ry1 <= ry0:
        return False
    # Fast reject
    if max(x0, x1) < rx0 or min(x0, x1) > rx1 or max(y0, y1) < ry0 or min(y0, y1) > ry1:
        return False
    # Endpoint inside
    if (rx0 <= x0 <= rx1 and ry0 <= y0 <= ry1) or (rx0 <= x1 <= rx1 and ry0 <= y1 <= ry1):
        return True
    # Parametric clip t in [0, 1]
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in [(-dx, x0 - rx0), (dx, rx1 - x0), (-dy, y0 - ry0), (dy, ry1 - y0)]:
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def check_text_collisions(
    fig: plt.Figure,
    name: str,
    max_overlap_px: float = 0.0,
    check_lines: bool = True,
    check_inset_globe: bool = True,
) -> list[str]:
    """Full-element zero-occlusion QA audit across ALL visible text artists, panel labels,
    legends, axis titles, Line2D curves/reference lines, and inset-vs-globe boundaries."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items: list[tuple[str, int, str, mpl.transforms.Bbox]] = []

    def _bbox(artist) -> mpl.transforms.Bbox | None:
        bb = artist.get_window_extent(renderer=renderer)
        if bb is None or bb.width <= 0 or bb.height <= 0:
            return None
        return bb

    all_axes: list[plt.Axes] = []
    for ax in fig.axes:
        all_axes.append(ax)
        for cax in getattr(ax, "child_axes", []):
            if cax not in all_axes:
                all_axes.append(cax)

    for ax_i, ax in enumerate(all_axes):
        for txt in ax.texts:
            s = txt.get_text().strip()
            if not s or not txt.get_visible():
                continue
            # Use pure glyph bbox for Annotation (avoid false union with intentional leader arrow)
            bb = mpl.text.Text.get_window_extent(txt, renderer=renderer)
            if bb is not None and bb.width > 0 and bb.height > 0:
                tag = "txt_halo" if txt.get_path_effects() else "txt"
                items.append((f"ax{ax_i}:{tag}:{s[:24]}", ax_i, tag, bb))
        for axis_tag, lbl in [("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)]:
            s = lbl.get_text().strip()
            if s and lbl.get_visible():
                bb = _bbox(lbl)
                if bb is not None:
                    items.append((f"ax{ax_i}:{axis_tag}:{s[:20]}", ax_i, axis_tag, bb))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb = _bbox(leg)
            if bb is not None:
                items.append((f"ax{ax_i}:legend", ax_i, "legend", bb))

    warnings_list: list[str] = []

    # 1. Text / Legend / AxisLabel vs Text / Legend / AxisLabel (0 px^2 tolerance)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            n1, _, _, b1 = items[i]
            n2, _, _, b2 = items[j]
            ix0 = max(b1.x0 + 1.5, b2.x0 + 1.5)
            iy0 = max(b1.y0 + 1.5, b2.y0 + 1.5)
            ix1 = min(b1.x1 - 1.5, b2.x1 - 1.5)
            iy1 = min(b1.y1 - 1.5, b2.y1 - 1.5)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter > max_overlap_px:
                    warnings_list.append(f"[{name}] BBox collision ({inter:.0f} px²): '{n1}' <-> '{n2}'")

    # 2. Text / Legend vs Line2D curves & reference lines (non-GeoAxes only; excludes haloed contour labels & pointer lines tagged '_nolegend_ptr')
    if check_lines:
        all_axes: list[plt.Axes] = []
    for ax in fig.axes:
        all_axes.append(ax)
        for cax in getattr(ax, "child_axes", []):
            if cax not in all_axes:
                all_axes.append(cax)

    for ax_i, ax in enumerate(all_axes):
            if "geo" in ax.spines:
                continue
            ax_items = [(n, tag, bb) for (n, ai, tag, bb) in items if ai == ax_i and tag in ("txt", "legend")]
            if not ax_items:
                continue
            ax_bb = ax.get_window_extent(renderer=renderer)
            for line in ax.lines:
                if not line.get_visible() or line.get_alpha() == 0:
                    continue
                if line.get_gid() in ("pointer", "bg_grid", "spaghetti"):
                    continue
                if (line.get_linewidth() or 0.0) < 0.45:
                    continue
                xy = line.get_xydata()
                if xy is None or len(xy) < 2:
                    continue
                disp = line.get_transform().transform(xy)
                for n_it, tag_it, bb_it in ax_items:
                    # Only check text/legend located inside the axes plotting box
                    if bb_it.x1 < ax_bb.x0 or bb_it.x0 > ax_bb.x1 or bb_it.y1 < ax_bb.y0 or bb_it.y0 > ax_bb.y1:
                        continue
                    hit = False
                    for k in range(len(disp) - 1):
                        x0, y0 = disp[k]
                        x1, y1 = disp[k + 1]
                        if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1)):
                            continue
                        if _segment_intersects_bbox(x0, y0, x1, y1, bb_it):
                            hit = True
                            break
                    if hit:
                        warnings_list.append(f"[{name}] Line2D slices '{n_it}' in ax{ax_i}")

    # 3. Inset/Legend Axes & Cross-Axes Axis Labels vs GeoAxes Globe Outline clearance check
    if check_inset_globe:
        geo_axes = [(i, ax) for i, ax in enumerate(fig.axes) if "geo" in ax.spines]
        geo_verts = []
        for gi, ax_g in geo_axes:
            geo_sp = ax_g.spines.get("geo")
            if geo_sp is not None:
                path = geo_sp.get_path().transformed(geo_sp.get_transform())
                if len(path.vertices) > 0:
                    geo_verts.append((gi, path.vertices))

        # 3a. Bivariate legend inset axes clearance (>= 8 px from any globe outline)
        leg_insets = [ax for ax in fig.axes if getattr(ax, "_nsc_bivariate_legend", False)]
        for ax_leg in leg_insets:
            lbb = ax_leg.get_tightbbox(renderer=renderer)
            if lbb is None:
                continue
            for gi, verts in geo_verts:
                inside_or_close = (
                    (verts[:, 0] >= lbb.x0 - 8.0)
                    & (verts[:, 0] <= lbb.x1 + 8.0)
                    & (verts[:, 1] >= lbb.y0 - 8.0)
                    & (verts[:, 1] <= lbb.y1 + 8.0)
                )
                if np.any(inside_or_close):
                    warnings_list.append(f"[{name}] Bivariate legend axes touches/crowds GeoAxes {gi} globe outline (<8 px)")

        # 3b. Cross-Axes check: axis labels (xlabel/ylabel) of any OTHER axes must NOT touch any GeoAxes globe perimeter
        for n_it, ai_it, tag_it, bb_it in items:
            if tag_it != "label":
                continue
            for gi, verts in geo_verts:
                if ai_it == gi:
                    continue
                hit_globe = (
                    (verts[:, 0] >= bb_it.x0 - 2.0)
                    & (verts[:, 0] <= bb_it.x1 + 2.0)
                    & (verts[:, 1] >= bb_it.y0 - 2.0)
                    & (verts[:, 1] <= bb_it.y1 + 2.0)
                )
                if np.any(hit_globe):
                    warnings_list.append(f"[{name}] Cross-Axes collision: '{n_it}' overlaps GeoAxes {gi} globe outline")

        # 3c. GeoAxes legends flagged with _nsc_exterior_legend must clear their own globe perimeter
        for gi, ax_g in geo_axes:
            if getattr(ax_g, "_nsc_exterior_legend", False) and ax_g.get_legend() is not None:
                lbb = ax_g.get_legend().get_window_extent(renderer=renderer)
                for g2, verts in geo_verts:
                    if g2 != gi:
                        continue
                    hit_self = (
                        (verts[:, 0] >= lbb.x0 - 2.0)
                        & (verts[:, 0] <= lbb.x1 + 2.0)
                        & (verts[:, 1] >= lbb.y0 - 2.0)
                        & (verts[:, 1] <= lbb.y1 + 2.0)
                    )
                    if np.any(hit_self):
                        warnings_list.append(f"[{name}] Exterior map legend touches GeoAxes {gi} globe outline")

    return warnings_list


def check_canvas_gutters(fig: plt.Figure, name: str, max_gutter_frac: float = 0.06) -> tuple[float, list[str]]:
    """Measure the maximum internal horizontal white gutter between stacked axes (excluding outer margins)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    intervals = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        bb = ax.get_tightbbox(renderer=renderer)
        if bb is None or bb.height < 2.0:
            continue
        intervals.append((bb.y0, bb.y1))
    if len(intervals) < 2:
        return 0.0, []
    intervals.sort()
    merged = [list(intervals[0])]
    for y0, y1 in intervals[1:]:
        if y0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], y1)
        else:
            merged.append([y0, y1])
    total_h = max(merged[-1][1] - merged[0][0], 1.0)
    max_gap = 0.0
    for i in range(len(merged) - 1):
        gap = (merged[i + 1][0] - merged[i][1]) / total_h
        if gap > max_gap:
            max_gap = gap
    warns = []
    if max_gap > max_gutter_frac:
        warns.append(f"[{name}] Internal horizontal white gutter {max_gap*100:.1f}% exceeds {max_gutter_frac*100:.1f}% limit")
    return max_gap, warns


def save_nsc_figure(fig: plt.Figure, out_stem: Path, close: bool = True) -> list[str]:
    """Run full-element zero-occlusion QA audit and save vector PDF + 400 DPI PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    col_warns = check_text_collisions(fig, out_stem.name, max_overlap_px=0.0, check_lines=True, check_inset_globe=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", dpi=400, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=400, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    status = "CLEAN" if not col_warns else f"{len(col_warns)} COLLISION(S)"
    print(f"  [NSC FIG] {out_stem.name} (.pdf + 400dpi .png) -> {status}")
    for w in col_warns:
        print(f"    [WARN] {w}")
    return col_warns
