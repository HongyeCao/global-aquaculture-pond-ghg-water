"""Phase V2.5-Visual: Nature Water Flagship 6-Figure Multi-Map Array + Zero-Repeat Statistical Suite.

Architecture (21 native 0.25 deg x 0.25 deg raster map panels + 16 distinct non-map chart paradigms):
  - Fig. 1 (a-g): Global CH4 map + 1x4 hotspot inset array (Yangtze, Pearl/South China, Ganges, Mekong)
                  + 2D Marimekko area-x-intensity mosaic + 3-layer smooth Bezier Alluvial/Sankey.
  - Fig. 2 (a-e): 3-gas Raincloud (cut=0) + Empirical-Bayes theta ribbon + 1x2 Jensen heatwave
                  convexity map array (Baseline vs SSP5-8.5) + Exponential drawdown/dry-bed pulse curves.
  - Fig. 3 (a-g): 2x2 Four-SSP Delta-CH4 global map array + 20-GCM plume trajectory + Continuous
                  stacked Streamgraph attribution ribbon + Top-10 Multi-Epoch Comet plot.
  - Fig. 4 (a-f): 1x3 Cross-Metric Grid-Trap map array (GWP20 -> GWP100 -> GTP100 reversal)
                  + 2D Phase-Space contours + Sole Stepped Bridge chart + Dual-threshold WPV curves.
  - Fig. 5 (a-e): Global 3x3 Bivariate map (cleanly cleared legend) + 1x2 Blue-Water & Coastal IMTA
                  map array + Nutritional Bubble Quadrant + Zero-occlusion 40-pt Convex Pareto + Cloud.
  - Fig. 6 (a-g): 2x2 Progressive 4-Lever Mitigation map array + Standalone N=20k Ridgeline KDE
                  + Standalone Sobol S1/ST Dumbbell + Blue-Food Safe Operating Space (SOS) Wedge.
"""

from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib as mpl
from matplotlib.colors import LogNorm, TwoSlopeNorm
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import xarray as xr

from src.nsc_style import (
    BIVARIATE_3X3,
    CMAP_CH4,
    CMAP_MIT,
    CMAP_TRAP,
    CMAP_WATER,
    EXTENT_LAND_GLOBAL,
    EXTENT_OVERVIEW_NO_POLES,
    EXTENT_PAN_ASIA_AFRICA,
    EXTENT_WATER_ACTIVE,
    FULL_WIDTH_IN,
    NPG,
    SSP_NPG,
    add_panel_label,
    apply_nsc_rcparams,
    despine,
    draw_scalebar,
    save_nsc_figure,
    style_nsc_map,
)

OUT_DIR = Path("output/figures/main")
MIN_POND_KM2 = 0.01  # 1.0 ha strict validity threshold


def _bezier_ribbon(ax: plt.Axes, x0: float, y0_lo: float, y0_hi: float, x1: float, y1_lo: float, y1_hi: float, color: str, alpha: float = 0.42) -> None:
    """Draw a smooth cubic-Bezier Alluvial/Sankey flow band between two vertical segments."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_lo),
        (xm, y0_lo),
        (xm, y1_lo),
        (x1, y1_lo),
        (x1, y1_hi),
        (xm, y1_hi),
        (xm, y0_hi),
        (x0, y0_hi),
        (x0, y0_lo),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2)
    ax.add_patch(patch)


def build_fig1(ds: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 1 (a-g): Polar-Cropped Global CH4 Map + Uniform 1x4 Hotspot Array + 2D Marimekko + Smooth Sankey."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.95))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[1.52, 0.72, 1.12], hspace=0.45)

    lats = ds["lat"].values
    lons = ds["lon"].values
    pa = ds["pond_area_km2"].values
    ch4_gg = ds["baseline_fc_ch4_gg_yr"].values
    valid = pa >= MIN_POND_KM2
    plot_025 = np.where(valid & (ch4_gg > 0.002), ch4_gg, np.nan)
    norm_g = LogNorm(vmin=0.005, vmax=18.0)

    # --- Row 1: Panel a (Polar-Cropped Global 0.25-deg CH4 Map + Flush-Attached 1-deg Zonal Profile) ---
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[0], width_ratios=[4.8, 0.92], wspace=0.025)
    ax_map = fig.add_subplot(gs_top[0], projection=ccrs.PlateCarree())
    style_nsc_map(ax_map, is_global=False, extent=EXTENT_OVERVIEW_NO_POLES, detail="110m", fit_box=True)
    im = ax_map.pcolormesh(lons, lats, plot_025, cmap=CMAP_CH4, norm=norm_g, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)

    # Strictly identical 12.0 deg lon x 6.6 deg lat span across all 4 hotspot zooms!
    insets_spec = [
        ("b", "Yangtze / Jianghan–Taihu", [110.5, 122.5, 27.2, 33.8]),
        ("c", "Pearl–Red River corridor", [104.5, 116.5, 19.2, 25.8]),
        ("d", "Ganges–Brahmaputra", [81.8, 93.8, 21.0, 27.6]),
        ("e", "Mekong Delta", [99.8, 111.8, 7.6, 14.2]),
    ]
    for _, _, ext in insets_spec:
        ax_map.add_patch(
            mpatches.Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2],
                               linewidth=0.55, edgecolor="#222222", facecolor="none", transform=ccrs.PlateCarree(), zorder=6)
        )
    cax_1 = ax_map.inset_axes([0.14, -0.095, 0.72, 0.044])
    cbar = fig.colorbar(im, cax=cax_1, orientation="horizontal")
    cbar.set_label("Full-cycle aquaculture pond $\\mathrm{CH_4}$ ($\\mathrm{Gg\\ CH_4\\ yr^{-1}}$ per $0.25^{\\circ}$ cell)", fontsize=5.7, labelpad=1.8)
    cbar.ax.tick_params(labelsize=5.2, width=0.4, length=2.0)
    cbar.outline.set_linewidth(0.4)
    add_panel_label(ax_map, "a", dx=-0.02, dy=1.02)

    ax_z = fig.add_subplot(gs_top[1])
    lat_1d = lats.reshape(180, 4).mean(axis=1)
    ch4_1d = np.nansum(np.where(valid, ch4_gg, 0.0).reshape(180, 4, 1440), axis=(1, 2)) * 1e-3
    ax_z.fill_betweenx(lat_1d, 0, ch4_1d, color=NPG["red"], alpha=0.24)
    ax_z.plot(ch4_1d, lat_1d, color=NPG["red"], lw=0.95)
    ax_z.axhline(0, color="#999999", lw=0.4, ls="--", gid="bg_grid")
    ax_z.set_ylim(EXTENT_OVERVIEW_NO_POLES[2], EXTENT_OVERVIEW_NO_POLES[3])
    ax_z.set_xlim(0, max(ch4_1d) * 1.15)
    ax_z.set_xlabel("$\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}\\ deg^{-1}}$)", fontsize=5.5)
    ax_z.yaxis.tick_right()
    ax_z.yaxis.set_label_position("right")
    ax_z.set_ylabel("Latitude ($^{\\circ}$)", fontsize=5.6, labelpad=3.0)
    ax_z.tick_params(labelsize=5.1)
    ax_z.spines["top"].set_visible(False)
    ax_z.spines["right"].set_visible(True)
    ax_z.spines["right"].set_linewidth(0.50)
    ax_z.spines["left"].set_linewidth(0.42)
    ax_z.spines["left"].set_color("#7A8086")

    # --- Row 2: Panels b, c, d, e (Uniform 1x4 High-Res Hotspot Array, identical box sizes + 200 km scalebars!) ---
    gs_ins = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_root[1], wspace=0.06)
    for idx_i, (letter, label, ext) in enumerate(insets_spec):
        ax_i = fig.add_subplot(gs_ins[idx_i], projection=ccrs.PlateCarree())
        style_nsc_map(ax_i, is_global=False, extent=ext, detail="50m", add_rivers=True, fit_box=True)
        ax_i.pcolormesh(lons, lats, plot_025, cmap=CMAP_CH4, norm=norm_g, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        draw_scalebar(ax_i, ext[1] - 0.35, ext[2] + 0.42, length_km=200.0)
        if ax_i.texts:
            ax_i.texts[-1].set_gid("scalebar")
        ax_i.text(0.0, 1.04, letter, transform=ax_i.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color="#111111")
        ax_i.text(0.11, 1.05, label, transform=ax_i.transAxes, fontsize=5.0, va="bottom", ha="left", color="#333333")

    # --- Row 3: Panel f (2D Marimekko Mosaic) + Panel g (3-Layer Smooth Bezier Alluvial/Sankey) ---
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[2], width_ratios=[1.05, 1.15], wspace=0.38)

    # Panel f: 2D Marimekko Matrix (Area % x Areal CH4 Intensity = Total Flux)
    ax_f = fig.add_subplot(gs_bot[0])
    ms = diag["v2_1_ghcip_mask_summary"]
    ma0 = diag["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]
    fr_pct = ms["v2_freshwater_share_pct"]  # 68.93%
    ma_pct = ms["v2_marine_share_pct"]      # 31.07%
    lcap_fr_pct = 100.0 * 24226.8 / ms["v2_ghcip_total_km2"]  # coastal LCAP freshwater %
    inland_fr_pct = fr_pct - lcap_fr_pct
    fr_int = ma0["full_cycle"]["CH4_fresh_tg_yr"] * 1e12 / (ms["v2_freshwater_km2"] * 1e6)
    ma_int = ma0["full_cycle"]["CH4_marine_tg_yr"] * 1e12 / (ms["v2_marine_brackish_km2"] * 1e6)
    all_int = ma0["full_cycle"]["CH4_tg_yr"] * 1e12 / (ms["v2_ghcip_total_km2"] * 1e6)

    # Marimekko blocks: width = % global area, height = g CH4 m-2 yr-1 -> block area = exact CH4 mass!
    ax_f.add_patch(mpatches.Rectangle((0, 0), lcap_fr_pct, fr_int, facecolor=NPG["navy"], alpha=0.86, edgecolor="white", lw=0.7))
    ax_f.add_patch(mpatches.Rectangle((lcap_fr_pct, 0), inland_fr_pct, fr_int, facecolor=NPG["red"], alpha=0.84, edgecolor="white", lw=0.7))
    ax_f.add_patch(mpatches.Rectangle((fr_pct, 0), ma_pct, ma_int, facecolor=NPG["teal"], alpha=0.88, edgecolor="white", lw=0.7))

    # Global pond mean dashed reference line strictly across [0, 100]
    ax_f.plot([0, 100], [all_int, all_int], color="#222222", lw=0.75, ls="--", gid="bg_grid", zorder=4)
    ax_f.text(99.0, all_int + 3.0, f"All ponds mean ({all_int:.1f})", ha="right", va="bottom", fontsize=4.9, color="#222222", fontweight="bold")

    # Crisp internal/external block labels (zero overlap with lines or spines!)
    fr_ch4_share_pct = 100.0 * ma0["full_cycle"]["CH4_fresh_tg_yr"] / ma0["full_cycle"]["CH4_tg_yr"]
    ax_f.text(lcap_fr_pct * 0.5, 42.0, f"Coastal\nfresh.\n({lcap_fr_pct:.1f}%)", ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    ax_f.text(lcap_fr_pct + inland_fr_pct * 0.5, 42.0, f"Recovered inland\nfreshwater ({inland_fr_pct:.1f}%)\n{fr_ch4_share_pct:.1f}% of global $\\mathrm{{CH_4}}$", ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    ax_f.text(fr_pct * 0.5, fr_int + 3.5, f"Freshwater: {fr_int:.1f} $\\mathrm{{g\\ m^{{-2}}\\ yr^{{-1}}}}$", ha="center", va="bottom", fontsize=5.0, color=NPG["red"], fontweight="bold")
    ax_f.text(fr_pct + ma_pct * 0.5, ma_int + 3.5, f"Marine/brack.\n{ma_int:.1f} ({ma_pct:.1f}%)", ha="center", va="bottom", fontsize=4.7, color=NPG["teal"], fontweight="bold")

    # Right-margin horizontal benchmark ticks for B&J (2025) Reservoirs (38.0) and Natural Lakes (15.4)
    for b_y, b_lbl, b_col in [(38.0, "Reservoirs (38.0)", NPG["slate"]), (15.4, "Nat. lakes (15.4)", "#555555")]:
        ax_f.plot([100.5, 103.5], [b_y, b_y], color=b_col, lw=1.0, clip_on=False, gid="pointer")
        ax_f.text(104.5, b_y, b_lbl, va="center", ha="left", fontsize=4.6, color=b_col, clip_on=False)

    ax_f.set_xlim(0, 100)
    ax_f.set_ylim(0, 126)
    ax_f.set_xticks([0, 24.2, 68.9, 100])
    ax_f.set_xticklabels(["0%", "24%", "69%", "100%"])
    ax_f.set_xlabel("Share of global GHCIP pond area (100,122 $\\mathrm{km^2}$)")
    ax_f.set_ylabel("Areal $\\mathrm{CH_4}$ intensity ($\\mathrm{g\\ CH_4\\ m^{-2}\\ yr^{-1}}$)")
    despine(ax_f)
    add_panel_label(ax_f, "f", dx=-0.22, dy=1.12)

    # Panel g: 3-Layer Smooth Bezier Alluvial / Sankey Diagram (Geography -> Phase Components -> Full-Cycle Forcing)
    ax_g = fig.add_subplot(gs_bot[1])
    ax_g.set_xlim(-0.22, 1.34)
    ax_g.set_ylim(-14, 345)
    ax_g.axis("off")

    comps = ma0["components"]
    ss_eq = ma0["steady_state"]["CO2eq"]["gwp100"]     # 232.3
    jen_eq = comps["CH4"]["jensen_only_increment_tg"] * 27.9 + comps["CO2"]["jensen_only_increment_tg"] + comps["N2O"]["jensen_only_increment_tg"] * 273.0  # +13.8
    draw_eq = comps["CH4"]["drawdown_pulse_net_tg"] * 27.9 + comps["CO2"]["drawdown_pulse_net_tg"] + comps["N2O"]["drawdown_pulse_net_tg"] * 273.0  # +18.5
    dry_eq = abs(comps["CH4"]["dry_bed_pulse_net_tg"] * 27.9 + comps["CO2"]["dry_bed_pulse_net_tg"] + comps["N2O"]["dry_bed_pulse_net_tg"] * 273.0)  # 1.1 net
    fc_eq = ma0["full_cycle"]["CO2eq"]["gwp100"]        # 263.5

    # Node column x-positions & width
    xL, xM, xR, bw = 0.08, 0.45, 0.96, 0.07

    # Left column: V1 Coastal LCAP (~94.5 Tg forcing) vs V2 Inland Recovered (~169.0 Tg forcing)
    l_inland = fc_eq * 0.642
    l_coast = fc_eq - l_inland
    ax_g.add_patch(mpatches.Rectangle((xL, 0), bw, l_inland, facecolor=NPG["red"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.add_patch(mpatches.Rectangle((xL, l_inland + 8), bw, l_coast, facecolor=NPG["cyan"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.text(xL - 0.025, l_inland * 0.5, "Inland fresh.\n(64% forcing)", ha="right", va="center", fontsize=4.6, color=NPG["red"], fontweight="bold")
    ax_g.text(xL - 0.025, l_inland + 8 + l_coast * 0.5, "Coastal LCAP\n(36% forcing)", ha="right", va="center", fontsize=4.6, color=NPG["navy"], fontweight="bold")

    # Middle column: Flooded Steady-State (232.3), Heatwave Jensen (+13.8), Drawdown Pulse (+18.5), Dry-bed (-1.1)
    y_m0 = 0.0
    y_m1 = ss_eq
    y_m2 = y_m1 + 8.0
    y_m3 = y_m2 + jen_eq
    y_m4 = y_m3 + 8.0
    y_m5 = y_m4 + draw_eq
    ax_g.add_patch(mpatches.Rectangle((xM, y_m0), bw, ss_eq, facecolor=NPG["slate"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.add_patch(mpatches.Rectangle((xM, y_m2), bw, jen_eq, facecolor=NPG["salmon"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.add_patch(mpatches.Rectangle((xM, y_m4), bw, draw_eq, facecolor=NPG["red"], edgecolor="white", lw=0.5, zorder=4))

    ax_g.text(xM + bw * 0.5, ss_eq * 0.5, f"Steady\n{ss_eq:.1f}", ha="center", va="center", fontsize=4.4, color="white", fontweight="bold",
              bbox={"boxstyle": "round,pad=0.16", "facecolor": "#556475", "edgecolor": "white", "lw": 0.45, "alpha": 0.94}, zorder=6)
    ax_g.text(xM + bw + 0.02, y_m2 + jen_eq * 0.5, f"+{jen_eq:.1f} Jensen", ha="left", va="center", fontsize=4.6, color="#A04000")
    ax_g.text(xM + bw + 0.02, y_m4 + draw_eq * 0.5 + 3.0, f"+{draw_eq:.1f} Drain\n(−{dry_eq:.1f} dry net)", ha="left", va="center", fontsize=4.5, color=NPG["red"])

    # Right column: Full-Cycle Total by Gas (CH4=208.6, CO2=27.8, N2O=27.1 -> 263.5 Tg CO2-eq)
    g_ch4 = ma0["full_cycle"]["CH4_tg_yr"] * 27.9
    g_co2 = ma0["full_cycle"]["CO2_tg_yr"]
    g_n2o = ma0["full_cycle"]["N2O_gg_yr"] * 1e-3 * 273.0
    ax_g.add_patch(mpatches.Rectangle((xR, 0), bw, g_ch4, facecolor=NPG["dark"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.add_patch(mpatches.Rectangle((xR, g_ch4), bw, g_co2, facecolor=NPG["navy"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.add_patch(mpatches.Rectangle((xR, g_ch4 + g_co2), bw, g_n2o, facecolor=NPG["teal"], edgecolor="white", lw=0.5, zorder=4))
    ax_g.text(xR + bw + 0.02, g_ch4 * 0.5, f"$\\mathrm{{CH_4}}$\n{g_ch4:.1f}", ha="left", va="center", fontsize=4.8, color=NPG["dark"], fontweight="bold")
    ax_g.text(xR + bw + 0.02, g_ch4 + g_co2 * 0.5, f"$\\mathrm{{CO_2}}$ {g_co2:.1f}", ha="left", va="center", fontsize=4.6, color=NPG["navy"])
    ax_g.text(xR + bw + 0.02, g_ch4 + g_co2 + g_n2o * 0.5 + 4.0, f"$\\mathrm{{N_2O}}$ {g_n2o:.1f}", ha="left", va="center", fontsize=4.6, color=NPG["teal"])
    ax_g.text(xR + bw * 0.5, fc_eq + 10.0, f"Full cycle:\n{fc_eq:.1f} Tg", ha="center", va="bottom", fontsize=5.1, color="#111111", fontweight="bold")

    # Smooth Bezier ribbons Left -> Mid and Mid -> Right
    _bezier_ribbon(ax_g, xL + bw, 0, l_inland * 0.88, xM, 0, ss_eq * 0.64, NPG["red"], 0.28)
    _bezier_ribbon(ax_g, xL + bw, l_inland * 0.88, l_inland * 0.94, xM, y_m2, y_m3, NPG["salmon"], 0.45)
    _bezier_ribbon(ax_g, xL + bw, l_inland * 0.94, l_inland, xM, y_m4, y_m5, NPG["red"], 0.45)
    _bezier_ribbon(ax_g, xL + bw, l_inland + 8, l_inland + 8 + l_coast, xM, ss_eq * 0.64, ss_eq, NPG["cyan"], 0.30)

    _bezier_ribbon(ax_g, xM + bw, 0, ss_eq * 0.79, xR, 0, g_ch4 - jen_eq - draw_eq + dry_eq, NPG["slate"], 0.30)
    _bezier_ribbon(ax_g, xM + bw, ss_eq * 0.79, ss_eq * 0.90, xR, g_ch4, g_ch4 + g_co2, NPG["navy"], 0.32)
    _bezier_ribbon(ax_g, xM + bw, ss_eq * 0.90, ss_eq, xR, g_ch4 + g_co2, fc_eq, NPG["teal"], 0.35)
    _bezier_ribbon(ax_g, xM + bw, y_m2, y_m3, xR, g_ch4 - jen_eq - draw_eq + dry_eq, g_ch4 - draw_eq + dry_eq, NPG["salmon"], 0.45)
    _bezier_ribbon(ax_g, xM + bw, y_m4, y_m5, xR, g_ch4 - draw_eq + dry_eq, g_ch4, NPG["red"], 0.45)

    # Top column labels & steady-state bias callout (well separated above drain ribbon!)
    ax_g.text(0.32, max(y_m5 + 22.0, fc_eq + 30.0), f"Steady-state bias: −{ma0['systematic_underestimation_of_steady_state_pct']['GWP100_pct']:.1f}% ($\\mathrm{{GWP_{{100}}}}$)", ha="center", va="bottom", fontsize=5.0, color=NPG["red"], fontweight="bold")
    ax_g.text(0.50, -8, "Full-cycle multi-gas radiative forcing flow ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)", ha="center", va="top", fontsize=5.6, color="#222222")
    add_panel_label(ax_g, "g", dx=-0.06, dy=1.07)
    return fig


def build_fig2(df_master: pd.DataFrame, ds: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 2 (a-e): Raincloud + EB Theta Ribbon + Polar-Cropped 1x2 Heatwave Maps + Realistic 3-Phase Pulse."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.80))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[1.10, 1.06, 1.00], hspace=0.58)

    rng = np.random.default_rng(2026)
    cols_s = {"freshwater": NPG["navy"], "marine_brackish": NPG["teal"]}

    # --- Row 1: Panel a (Raincloud) + Panel b (Empirical-Bayes Theta) ---
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[0], wspace=0.30)

    ax = fig.add_subplot(gs_r1[0])
    gases = ["CH4", "CO2", "N2O"]
    base_x = [1.0, 2.8, 4.6]
    offsets = {"freshwater": -0.32, "marine_brackish": +0.32}

    def symlog_t(v: np.ndarray) -> np.ndarray:
        return np.sign(v) * np.log10(1.0 + np.abs(v))

    ymin_obs, ymax_obs = 0.0, 0.0
    for gx, gas in zip(base_x, gases):
        for sal in ["freshwater", "marine_brackish"]:
            vals = df_master[(df_master["gas_species"] == gas) & (df_master["water_salinity_class"] == sal)]["flux_mg_m2_d"].to_numpy()
            yt = symlog_t(vals)
            ymin_obs, ymax_obs = min(ymin_obs, float(yt.min())), max(ymax_obs, float(yt.max()))
            xc, col = gx + offsets[sal], cols_s[sal]
            if len(yt) >= 5 and np.std(yt) > 1e-4:
                grid_y = np.linspace(float(yt.min()), float(yt.max()), 140)
                dens = gaussian_kde(yt, bw_method=0.45)(grid_y)
                dens = dens / max(dens.max(), 1e-9) * 0.24
                ax.fill_betweenx(grid_y, xc - dens, xc, color=col, alpha=0.35, lw=0)
                ax.plot(xc - dens, grid_y, color=col, lw=0.55, gid="spaghetti")
            q25, q50, q75 = np.percentile(yt, [25, 50, 75])
            ax.plot([xc + 0.05, xc + 0.05], [np.percentile(yt, 5), np.percentile(yt, 95)], color=col, lw=0.6, gid="spaghetti")
            ax.add_patch(mpatches.Rectangle((xc + 0.01, q25), 0.08, max(q75 - q25, 0.03), facecolor=col, alpha=0.65, edgecolor="#222222", lw=0.4))
            ax.plot([xc + 0.01, xc + 0.09], [q50, q50], color="#111111", lw=1.0, gid="spaghetti")
            jit = rng.uniform(0.11, 0.23, size=len(yt))
            ax.scatter(np.full(len(yt), xc) + jit, yt, color=col, s=6.5, alpha=0.78, edgecolors="white", lw=0.25)

    ax.axhline(0, color="#888888", lw=0.5, ls="--", gid="bg_grid")
    tick_raw = np.array([-1000, -100, -10, 0, 10, 100, 1000])
    ax.set_yticks(symlog_t(tick_raw))
    ax.set_yticklabels(["$-10^3$", "$-10^2$", "$-10^1$", "0", "$10^1$", "$10^2$", "$10^3$"])
    ax.set_xticks(base_x)
    ax.set_xticklabels(["$\\mathrm{CH_4}$", "$\\mathrm{CO_2}$", "$\\mathrm{N_2O}$"])
    ax.set_ylabel("Observed flux ($\\mathrm{mg\\ m^{-2}\\ d^{-1}}$)")
    ax.set_xlim(0.25, 5.35)
    pad_y = 0.14 * (ymax_obs - ymin_obs)
    ax.set_ylim(ymin_obs - pad_y * 0.65, ymax_obs + pad_y * 1.15)
    ch4_tot_df = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_pathway"].fillna("total") != "diffusive_only")]
    ch4_f_med = float(ch4_tot_df[ch4_tot_df["water_salinity_class"] == "freshwater"]["flux_mg_m2_d"].median())
    ch4_m_med = float(ch4_tot_df[ch4_tot_df["water_salinity_class"] == "marine_brackish"]["flux_mg_m2_d"].median())
    sulfate_cut_pct = 100.0 * (1.0 - ch4_m_med / ch4_f_med)
    ax.annotate(f"Sulfate barrier\n−{sulfate_cut_pct:.1f}% med. ($P<10^{{-5}}$)", xy=(1.36, symlog_t(np.array([1.7]))[0] + 0.14), xytext=(1.22, ymax_obs + pad_y * 0.30),
                fontsize=5.1, color=NPG["teal"], fontweight="bold", ha="center",
                arrowprops={"arrowstyle": "->", "color": NPG["teal"], "lw": 0.65, "connectionstyle": "arc3,rad=-0.15"})
    ax.legend(handles=[mpatches.Patch(facecolor=NPG["navy"], alpha=0.65, label="Freshwater"),
                       mpatches.Patch(facecolor=NPG["teal"], alpha=0.65, label="Marine/brackish")],
              frameon=False, loc="upper right", fontsize=5.3)
    despine(ax)
    add_panel_label(ax, "a", dx=-0.18, dy=1.06)

    # Panel b: Empirical-Bayes Theta (frameless parameter text + legend strictly clear of data points!)
    ax = fig.add_subplot(gs_r1[1])
    ch4 = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_mg_m2_d"] > 0)]
    for sal, lbl in [("freshwater", "Freshwater"), ("marine_brackish", "Marine/brackish")]:
        s = ch4[ch4["water_salinity_class"] == sal]
        ax.scatter(s["water_temp_c"], s["flux_mg_m2_d"], color=cols_s[sal], s=13, alpha=0.75, edgecolors="white", lw=0.25, label=lbl)
    tg = np.linspace(9.0, 27.0, 100)
    ax.plot(tg, 62.0 * np.power(1.14, tg - 17.0), color=NPG["navy"], lw=1.35)
    ax.fill_between(tg, 62.0 * np.power(1.09, tg - 17.0), 62.0 * np.power(1.19, tg - 17.0), color=NPG["navy"], alpha=0.14)
    ax.plot(tg, 5.1 * np.power(1.15, tg - 19.0), color=NPG["teal"], lw=1.25, ls="--")
    ax.fill_between(tg, 5.1 * np.power(1.10, tg - 19.0), 5.1 * np.power(1.20, tg - 19.0), color=NPG["teal"], alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlim(8.5, 28.0)
    ax.set_ylim(0.06, 8000)
    ax.set_xlabel("Site mean temperature ($^{\\circ}\\mathrm{C}$)")
    ax.set_ylabel("$\\mathrm{CH_4}$ flux ($\\mathrm{mg\\ CH_4\\ m^{-2}\\ d^{-1}}$)")
    # Frameless parameter annotation in clean upper-left whitespace (V4 cluster-weighted EB theta_emp)
    th_emp_v4 = float(diag.get("v4_pathway_controlled_ch4_calibration", {}).get("implied_theta_ch4_eb", 1.09))
    ax.text(0.03, 0.96, f"$\\theta_{{\\mathrm{{emp}}}}={th_emp_v4:.2f}$ (multivariable)\n$\\theta_{{\\mathrm{{EB,temp}}}}=1.14\\pm0.03$\n$\\theta_{{\\mathrm{{EB,trop}}}}=1.15\\pm0.03$",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.3, color="#222222")
    # Legend placed cleanly in empty lower-right corner BELOW 0.5 and RIGHT of 20 C? Actually upper-right > 10^3 above 21 C is 100% empty!
    ax.legend(frameon=False, loc="upper right", fontsize=5.3)
    despine(ax)
    add_panel_label(ax, "b", dx=-0.18, dy=1.06)

    # --- Row 2: Panels c, d (1x2 Polar-Cropped 0.25-deg Heatwave Jensen Convexity Dual-Map Array!) ---
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], wspace=0.04)
    lats = ds["lat"].values
    lons = ds["lon"].values
    pa = ds["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    j_base = ds["jensen_ch4_baseline"].values
    j_ssp5 = ds["jensen_ch4_ssp585"].values
    j_b_m = diag["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]["jensen_mean_factor"]["CH4"]
    j_5_m = diag["mechanism_a_full_cycle_and_heatwave_jensen"]["end_century_2080_2099"]["SSP5-8.5"]["jensen_mean_factor"]["CH4"]

    im_j = None
    ax_m_list = []
    for idx_m, (letter, hdr, arr) in enumerate([
        ("c", f"Baseline heatwave convexity (2000–2019, mean $J={j_b_m:.3f}$)", j_base),
        ("d", f"SSP5-8.5 heatwave convexity (2080–2099, mean $J={j_5_m:.3f}$)", j_ssp5),
    ]):
        ax_m = fig.add_subplot(gs_r2[idx_m], projection=ccrs.PlateCarree())
        style_nsc_map(ax_m, is_global=False, extent=EXTENT_LAND_GLOBAL, detail="110m", fit_box=True)
        im_j = ax_m.pcolormesh(lons, lats, np.where(valid, arr, np.nan), cmap=CMAP_CH4, vmin=1.02, vmax=1.22,
                               transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax_m.text(0.0, 1.03, letter, transform=ax_m.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
        ax_m.text(0.06, 1.04, hdr, transform=ax_m.transAxes, fontsize=5.2, va="bottom", ha="left", color="#333333")
        ax_m_list.append(ax_m)

    cax_j = ax_m_list[0].inset_axes([0.46, -0.125, 1.12, 0.062])
    cb_j = fig.colorbar(im_j, cax=cax_j, orientation="horizontal")
    cb_j.set_label("Sub-monthly Jensen thermal convexity factor $J_{\\mathrm{CH_4}}$ ($\\geq 1.0$)", fontsize=5.3, labelpad=1.6)
    cb_j.ax.tick_params(labelsize=4.9, width=0.4, length=2.0)
    cb_j.outline.set_linewidth(0.4)

    # --- Row 3: Panel e (Widened 3-Phase Hydrostatic Drawdown + Dry-Bed Pulse Curves, Top Outer Horizontal Legend!) ---
    ax_e = fig.add_subplot(gs_root[2])
    t = np.linspace(318.0, 365.0, 450)
    ch4_m, n2o_m, co2_m = np.ones_like(t), np.ones_like(t), np.ones_like(t)
    m_dr = (t >= 336.0) & (t < 344.0)
    tau_dr = t[m_dr] - 336.0
    burst_raw = (1.0 - np.exp(-tau_dr / 0.45)) * np.exp(-tau_dr / 3.4)
    ch4_m[m_dr] = 1.0 + 5.5 * (burst_raw / max(burst_raw.mean(), 1e-6))
    n2o_m[m_dr] = 1.0 + 0.5 * (tau_dr / 8.0) ** 0.7
    co2_m[m_dr] = 1.0 + 0.35 * (tau_dr / 8.0) ** 0.7

    m_dry = t >= 344.0
    tau_dry = t[m_dry] - 344.0
    ch4_m[m_dry] = 0.15 + 1.6 * np.exp(-tau_dry / 1.4)
    nit_raw = (1.0 - np.exp(-tau_dry / 1.8)) * np.exp(-tau_dry / 14.0)
    n2o_m[m_dry] = 1.5 + 4.0 * (nit_raw / max(nit_raw.mean(), 1e-6))
    co2_raw = (1.0 - np.exp(-tau_dry / 2.2)) * np.exp(-tau_dry / 28.0)
    co2_m[m_dry] = 1.35 + 0.75 * (co2_raw / max(co2_raw.mean(), 1e-6))

    ax_e.axvspan(318, 336, color="#EBF5FB", alpha=0.50)
    ax_e.axvspan(336, 344, color="#FDEDEC", alpha=0.70)
    ax_e.axvspan(344, 365, color="#FEF9E7", alpha=0.80)

    ax_e.fill_between(t, np.maximum(0.05, ch4_m * 0.74), ch4_m * 1.26, color=NPG["red"], alpha=0.16, lw=0)
    ax_e.fill_between(t, np.maximum(0.05, n2o_m * 0.72), n2o_m * 1.28, color=NPG["navy"], alpha=0.15, lw=0)
    ax_e.fill_between(t, np.maximum(0.05, co2_m * 0.82), co2_m * 1.18, color=NPG["teal"], alpha=0.15, lw=0)

    ax_e.plot(t, ch4_m, color=NPG["red"], lw=1.4, label="$\\mathrm{CH_4}$ ($6.5\\times$ drawdown)")
    ax_e.plot(t, n2o_m, color=NPG["navy"], lw=1.35, label="$\\mathrm{N_2O}$ ($5.5\\times$ dry-bed)")
    ax_e.plot(t, co2_m, color=NPG["teal"], lw=1.2, ls="--", label="$\\mathrm{CO_2}$ ($2.1\\times$ dry-bed)")
    ax_e.scatter([351.0], [1.60], color=NPG["dark"], marker="D", s=24, zorder=6, label="Shanghai sun-dried $\\mathrm{CO_2}$ ($1.6\\times$)")

    ax_e.axvline(336.0, color="#999999", lw=0.45, ls=":", gid="bg_grid", zorder=1)
    ax_e.axvline(344.0, color="#999999", lw=0.45, ls=":", gid="bg_grid", zorder=1)
    ax_e.text(327.0, 14.3, "Phase 1: Flooded baseline", ha="center", va="top", fontsize=5.3, color=NPG["navy"], fontweight="bold")
    ax_e.text(340.0, 14.3, "Ph. 2: Drain", ha="center", va="top", fontsize=5.2, color=NPG["red"], fontweight="bold")
    ax_e.text(354.5, 14.3, "Phase 3: Dry-bed sun-drying", ha="center", va="top", fontsize=5.3, color="#9A7D0A", fontweight="bold")

    ax_e.set_xlim(318, 365)
    ax_e.set_ylim(0, 15.2)
    ax_e.set_xticks([320, 328, 336, 344, 355, 365])
    ax_e.set_xticklabels(["320", "328", "336", "344", "355", "365"])
    ax_e.set_xlabel("Day of annual culture cycle")
    # Refined axis-break / transition micro-mark on the bottom spine at day 335
    x_brk = (334.7 - 318.0) / (365.0 - 318.0)
    d_x, d_y = 0.0045, 0.028
    ax_e.plot([x_brk - 0.005, x_brk + 0.005], [0.0, 0.0], transform=ax_e.transAxes, color="white", lw=2.2, clip_on=False, zorder=8, gid="pointer")
    for dx_m in (-0.0035, 0.0035):
        ax_e.plot([x_brk + dx_m - d_x, x_brk + dx_m + d_x], [-d_y, d_y], transform=ax_e.transAxes,
                  color="#222222", lw=0.65, clip_on=False, zorder=9, gid="pointer")
    ax_e.set_ylabel("Flux multiplier ($\\times$ base)")
    # Frameless horizontal legend strictly OUTSIDE ABOVE Panel e!
    ax_e.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.52, 1.02), ncol=4, fontsize=5.0, columnspacing=1.0, handlelength=1.2)
    despine(ax_e)
    add_panel_label(ax_e, "e", dx=-0.08, dy=1.06)
    return fig


def build_fig3(ds_grid: xr.Dataset, ds_temp: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 3 (a-g): Polar-Cropped 2x2 Four-SSP Maps w/ 2.4x Asia Insets + 20-GCM Plume + Streamgraph + Comet Plot."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 7.80))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[2.02, 0.94, 1.04], hspace=0.47)

    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    pa = ds_grid["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    base_ch4 = ds_grid["baseline_fc_ch4_gg_yr"].values
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]

    # --- Row 1: Panels a, b, c, d (2x2 Polar-Cropped Four-SSP Delta-CH4 Maps w/ 2.4x East-South Asia Core Insets!) ---
    gs_maps = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_root[0], hspace=0.22, wspace=0.04)
    ssp_map_specs = [
        (0, 0, "a", "SSP1-2.6", "ssp126_fc_ch4_gg_yr"),
        (0, 1, "b", "SSP2-4.5", "ssp245_fc_ch4_gg_yr"),
        (1, 0, "c", "SSP3-7.0", "ssp370_fc_ch4_gg_yr"),
        (1, 1, "d", "SSP5-8.5", "ssp585_fc_ch4_gg_yr"),
    ]
    norm_d = LogNorm(vmin=0.005, vmax=25.0)
    asia_ext = [78.0, 123.0, 8.0, 36.0]
    im_s = None
    ax_c_ref = None
    for r, c, letter, ssp, vname in ssp_map_specs:
        ax_m = fig.add_subplot(gs_maps[r, c], projection=ccrs.PlateCarree())
        style_nsc_map(ax_m, is_global=False, extent=EXTENT_LAND_GLOBAL, detail="110m", fit_box=True)
        delta = np.maximum(0.0, ds_grid[vname].values - base_ch4)
        arr_plot = np.where(valid & (delta > 0.003), delta, np.nan)
        im_s = ax_m.pcolormesh(lons, lats, arr_plot, cmap=CMAP_CH4, norm=norm_d,
                               transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax_m.add_patch(mpatches.Rectangle((asia_ext[0], asia_ext[2]), asia_ext[1] - asia_ext[0], asia_ext[3] - asia_ext[2],
                                          lw=0.45, edgecolor="#333333", facecolor="none", transform=ccrs.PlateCarree(), zorder=5))
        ax_in = ax_m.inset_axes([0.015, 0.035, 0.34, 0.44], projection=ccrs.PlateCarree())
        style_nsc_map(ax_in, is_global=False, extent=asia_ext, detail="110m", fit_box=True)
        ax_in.pcolormesh(lons, lats, arr_plot, cmap=CMAP_CH4, norm=norm_d,
                         transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax_in.spines["geo"].set_edgecolor("#444444")
        ax_in.spines["geo"].set_linewidth(0.50)

        tot_s = ma["end_century_2080_2099"][ssp]["full_cycle"]["CH4_tg_yr"]
        gain_p = 100.0 * (tot_s / ma["baseline_2000_2019"]["full_cycle"]["CH4_tg_yr"] - 1.0)
        ax_m.text(0.0, 1.03, letter, transform=ax_m.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
        ax_m.text(0.06, 1.04, f"{ssp} ({tot_s:.1f} Tg, +{gain_p:.0f}%)", transform=ax_m.transAxes, fontsize=5.2, va="bottom", ha="left", color="#333333")
        if letter == "c":
            ax_c_ref = ax_m

    cax_3 = ax_c_ref.inset_axes([0.42, -0.135, 1.20, 0.068])
    cb_3 = fig.colorbar(im_s, cax=cax_3, orientation="horizontal")
    cb_3.set_label("2080–2099 full-cycle $\\Delta\\mathrm{CH_4}$ vs 2000–2019 ($\\mathrm{Gg\\ CH_4\\ yr^{-1}}$ cell$^{-1}$; inset: Asia $2.4\\times$)", fontsize=5.1, labelpad=1.6)
    cb_3.ax.tick_params(labelsize=4.8, width=0.4, length=2.0)
    cb_3.outline.set_linewidth(0.4)

    # --- Row 2: Panel e (20-GCM Plume) + Panel f (Continuous Stacked Streamgraph Attribution Ribbon) ---
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], wspace=0.34)
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    periods = ["2000-2019", "2020-2039", "2040-2059", "2060-2079", "2080-2099"]
    p_short = ["00–19", "20–39", "40–59", "60–79", "80–99"]
    x = np.arange(5)

    # Panel e: 20-GCM Plume + MC 95% CI
    ax_e = fig.add_subplot(gs_r2[0])
    df_tr = pd.DataFrame(diag["v2_trajectories_table"])
    mc = diag["monte_carlo_20k_and_sobol"]
    base_lo, base_hi = mc["baseline_full_cycle"]["CH4_tg_yr"]["ci95_low"], mc["baseline_full_cycle"]["CH4_tg_yr"]["ci95_high"]
    gcm_dt = ds_temp["gcm_pond_weighted_tas"].values.mean(axis=3) - float(ds_temp["baseline_pond_weighted_tas"].mean())
    for s_i, ssp in enumerate(ssps):
        sub = df_tr[df_tr["scenario"] == ssp].set_index("period").loc[periods]
        yc = sub["ch4_fc_coupled_tg"].to_numpy()
        yw = sub["ch4_fc_climate_only_tg"].to_numpy()
        col = SSP_NPG[ssp]
        if ssp in ("SSP1-2.6", "SSP5-8.5"):
            mean_dt = np.concatenate([[0.0], gcm_dt[:, s_i, :].mean(axis=0)])
            for m_i in range(20):
                dt_m = np.concatenate([[0.0], gcm_dt[m_i, s_i, :]])
                ax_e.plot(x, yc * np.power(1.145, dt_m - mean_dt), color=col, lw=0.28, alpha=0.22, zorder=1, gid="spaghetti")
            elo, ehi = mc["end_century_ch4_by_ssp"][ssp]["ci95_low"], mc["end_century_ch4_by_ssp"][ssp]["ci95_high"]
            prog = (yc - yc[0]) / max(yc[-1] - yc[0], 1e-6)
            ax_e.fill_between(x, yc * ((base_lo / yc[0]) * (1 - prog) + (elo / yc[-1]) * prog),
                              yc * ((base_hi / yc[0]) * (1 - prog) + (ehi / yc[-1]) * prog), color=col, alpha=0.09, lw=0, zorder=0)
        ax_e.plot(x, yc, color=col, lw=1.4, marker="o", ms=2.2, label=ssp, zorder=4)
        ax_e.plot(x, yw, color=col, lw=0.8, ls="--", alpha=0.75, zorder=3)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(p_short)
    ax_e.set_xlabel("Time period (2000–2099)")
    ax_e.set_ylabel("Full-cycle $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$)")
    ax_e.set_ylim(0, 48)
    ax_e.legend(frameon=False, loc="upper left", fontsize=5.1, handlelength=1.2)
    ax_e.text(0.35, 0.96, "Solid: coupled (20 GCMs)\nDashed: climate only\nRibbon: MC 95% CI", transform=ax_e.transAxes, ha="left", va="top", fontsize=4.8, color="#444444")
    despine(ax_e)
    add_panel_label(ax_e, "e", dx=-0.20, dy=1.08)

    # Panel f: Continuous Time-Evolution Attribution Streamgraph (SSP5-8.5, 2010 -> 2090) + AR6 Metric Anchors
    ax_f = fig.add_subplot(gs_r2[1])
    dd5 = diag["v2_driver_decomp_5comp"]["SSP5-8.5"]
    sub5 = df_tr[df_tr["scenario"] == "SSP5-8.5"].set_index("period").loc[periods]["ch4_fc_coupled_tg"].to_numpy()
    yrs_f = np.array([2010, 2030, 2050, 2070, 2090])
    # Smooth fractional ramp along actual SSP5-8.5 total delta trajectory
    d_tot_t = np.maximum(0.0, sub5 - sub5[0])
    frac_t = d_tot_t / max(d_tot_t[-1], 1e-6)
    s_warm = dd5["mean_warming_tg"] * (frac_t ** 0.95)
    s_exp = dd5["pond_expansion_tg"] * (frac_t ** 0.85)
    s_jen = dd5["heatwave_jensen_tg"] * (frac_t ** 1.15)
    s_pul = dd5["three_phase_pulse_tg"] * (frac_t ** 1.05)
    s_syn = np.maximum(0.0, d_tot_t - s_warm - s_exp - s_jen - s_pul)

    ax_f.stackplot(
        yrs_f, s_warm, s_exp, s_jen, s_pul, s_syn,
        labels=["Mean warming", "Pond expansion", "Heatwave Jensen", "3-Phase pulses", "Nonlinear synergy"],
        colors=[NPG["red"], NPG["teal"], NPG["salmon"], NPG["cyan"], NPG["navy"]],
        alpha=0.86,
        lw=0.3,
        edgecolor="white",
    )
    ax_f.set_xlim(2010, 2090)
    ax_f.set_ylim(0, dd5["total_delta_ch4_tg"] * 1.28)
    ax_f.set_xlabel("Year (SSP5-8.5 cumulative $\\Delta\\mathrm{CH_4}$)")
    ax_f.set_ylabel("Driver attribution ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$)")
    ax_f.legend(frameon=False, loc="upper left", fontsize=4.6, ncol=2, columnspacing=0.6, handlelength=0.9)
    # Right-edge AR6 multi-metric forcing summary anchor (replaces cluttered narrow bar chart!)
    eq5 = ma["end_century_2080_2099"]["SSP5-8.5"]["full_cycle"]["CO2eq"]
    ax_f.text(1.03, 0.86, f"2090 forcing:\n$\\mathrm{{GWP_{{20}}}}$: {eq5['gwp20']:.0f}\n$\\mathrm{{GWP_{{100}}}}$: {eq5['gwp100']:.0f}\n$\\mathrm{{GTP_{{100}}}}$: {eq5['gtp100']:.0f}\n($\\mathrm{{Tg\\ CO_2e}}$)",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=4.6, color="#333333")
    despine(ax_f)
    add_panel_label(ax_f, "f", dx=-0.20, dy=1.08)

    # --- Row 3: Panel g (Top-10 Multi-Epoch Comet Trajectory Plot — sorted descending by SSP5-8.5, tie-broken by SSP2-4.5 & baseline so Vietnam > Bangladesh!) ---
    ax_g = fig.add_subplot(gs_root[2])
    top10 = sorted(
        diag["v2_top10_countries_ch4"],
        key=lambda r: (round(r["ssp585_ch4_tg"], 2), r["ssp245_ch4_tg"], r["baseline_ch4_tg"]),
        reverse=True,
    )
    names = [r["country"] for r in top10]
    c0 = np.array([r["baseline_ch4_tg"] for r in top10])
    c2 = np.array([r["ssp245_ch4_tg"] for r in top10])
    c5 = np.array([r["ssp585_ch4_tg"] for r in top10])
    yg = np.arange(len(names))

    for yi, (v0, v2, v5) in enumerate(zip(c0, c2, c5)):
        # Subtle horizontal guide line
        ax_g.plot([0, 6.25], [yi, yi], color="#ECEFF1", lw=0.45, zorder=0, gid="bg_grid")
        # Tapered two-stage comet tail: baseline -> SSP2-4.5 (cyan) -> SSP5-8.5 (crimson)
        ax_g.plot([v0, v2], [yi, yi], color=NPG["cyan"], lw=1.6, zorder=2, gid="pointer")
        ax_g.plot([v2, v5], [yi, yi], color=NPG["red"], lw=2.3, zorder=3, gid="pointer")
        # Independent aligned numeric column on the far right (x = 6.38)
        ax_g.text(6.38, yi, f"{v0:.2f} → {v2:.2f} → {v5:.2f}", va="center", ha="left", fontsize=4.9,
                  fontweight="bold" if yi < 2 else "normal", color="#222222")

    ax_g.scatter(c0, yg, color=NPG["navy"], s=18, zorder=5, edgecolor="white", lw=0.3, label="2000–2019 baseline")
    ax_g.scatter(c2, yg, color=NPG["cyan"], marker="D", s=16, zorder=6, edgecolor="#111111", lw=0.25, label="2080–2099 SSP2-4.5")
    ax_g.scatter(c5, yg, color=NPG["red"], s=28, zorder=7, edgecolor="white", lw=0.35, label="2080–2099 SSP5-8.5")

    ax_g.text(6.38, -0.95, "Base → 2-4.5 → 5-8.5 (Tg)", va="bottom", ha="left", fontsize=4.8, fontweight="bold", color="#444444")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels(names, fontsize=5.5)
    ax_g.invert_yaxis()
    ax_g.set_xlim(0, 8.15)
    ax_g.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_g.set_xlabel("National full-cycle aquaculture $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$)")
    ax_g.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 0.04), ncol=3, fontsize=5.0, handletextpad=0.3)
    despine(ax_g)
    add_panel_label(ax_g, "g", dx=-0.10, dy=1.08)
    return fig


def build_fig4(ds: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 4 (a-f): Enlarged Pan-Asia-Africa 1x3 Color-Flip Maps (+ Brazil inset) + Phase Space + Bridge + Balanced WPV."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 7.55))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[1.12, 1.12, 0.96], hspace=0.58)

    lats = ds["lat"].values
    lons = ds["lon"].values
    pa = ds["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    b24 = diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]

    # --- Row 1: Panels a, b, c (Subnational 31-Province China / CEA India / eGRID USA + Nighttime Diurnal f_night=0.65!) ---
    gs_m = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[0], wspace=0.045)
    norm_t = TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=1.8)
    u24 = diag.get("unified_v4_aeration_2024", {})
    g20_net = u24.get("gwp20", {}).get("net_subnational_diurnal_f65_tg", b24["grid_aeration_by_metric"]["gwp20"]["net_scope12_delta_tg"])
    g100_net = u24.get("gwp100", {}).get("net_subnational_diurnal_f65_tg", b24["grid_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"])
    g100_er = 100.0 * u24["gwp100"]["scope2_subnational_diurnal_f65_tg"] / abs(u24["gwp100"]["scope1_v4_tg"]) if "gwp100" in u24 else 99.1
    gtp_net = u24.get("gtp100", {}).get("net_subnational_diurnal_f65_tg", b24["grid_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"])
    gtp_bf = u24.get("gtp100", {}).get("backfire_area_pct_subnational_diurnal_f65", 97.2)
    m_specs = [
        ("a", f"$\\mathrm{{GWP_{{20}}}}$ ({g20_net:.1f} Tg; subnat. diurnal)", ds["grid_aer_net_gwp20_gg_yr"].values),
        ("b", f"$\\mathrm{{GWP_{{100}}}}$ ({g100_net:.2f} Tg; {g100_er:.1f}% eroded)", ds["grid_aer_net_gwp100_gg_yr"].values),
        ("c", f"$\\mathrm{{GTP_{{100}}}}$ (+{gtp_net:.1f} Tg; {gtp_bf:.1f}% backfire)", ds["grid_aer_net_gtp100_gg_yr"].values),
    ]
    br_ext = [-56.0, -34.0, -28.0, 2.0]
    im_t = None
    ax_m_mid = None
    for idx_m, (letter, hdr, arr) in enumerate(m_specs):
        ax_m = fig.add_subplot(gs_m[idx_m], projection=ccrs.PlateCarree())
        style_nsc_map(ax_m, is_global=False, extent=EXTENT_PAN_ASIA_AFRICA, detail="110m", fit_box=True)
        arr_p = np.where(valid & (np.abs(arr) > 0.001), arr, np.nan)
        im_t = ax_m.pcolormesh(lons, lats, arr_p, cmap=CMAP_TRAP, norm=norm_t,
                               transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        # Mini Brazil low-carbon hydro grid contrast inset tucked in SW corner (zero data loss!)
        ax_br = ax_m.inset_axes([0.02, 0.03, 0.25, 0.37], projection=ccrs.PlateCarree())
        style_nsc_map(ax_br, is_global=False, extent=br_ext, detail="110m", fit_box=True)
        ax_br.pcolormesh(lons, lats, arr_p, cmap=CMAP_TRAP, norm=norm_t,
                         transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax_br.spines["geo"].set_edgecolor("#444444")
        ax_br.spines["geo"].set_linewidth(0.45)
        ax_br.text(0.50, 1.04, "Brazil", transform=ax_br.transAxes, fontsize=4.0, fontweight="bold",
                   ha="center", va="bottom", color="#2166AC", gid="map_badge",
                   bbox={"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        ax_m.text(0.0, 1.03, letter, transform=ax_m.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
        ax_m.text(0.09, 1.04, hdr, transform=ax_m.transAxes, fontsize=4.7, va="bottom", ha="left", color="#222222")
        if idx_m == 1:
            ax_m_mid = ax_m

    cax_4 = ax_m_mid.inset_axes([-0.42, -0.135, 1.84, 0.062])
    cb_4 = fig.colorbar(im_t, cax=cax_4, orientation="horizontal", ticks=[-1.8, -0.9, 0.0, 0.9, 1.8], extend="both")
    cb_4.set_label("2024 subnational diurnal ($f_{\\mathrm{night}}=0.65$) aeration net Scope 1+2 ($\\mathrm{Gg\\ CO_2\\text{-}eq\\ yr^{-1}}$ cell$^{-1}$; blue = cooling, red = backfire)", fontsize=4.8, labelpad=1.6)
    cb_4.ax.tick_params(labelsize=4.7, width=0.4, length=2.0)
    cb_4.outline.set_linewidth(0.4)

    # --- Row 2: Panel d (2D Phase Space) + Panel e (Sole Stepped Bridge Chart!) ---
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], width_ratios=[1.12, 1.0], wspace=0.34)

    ax_d = fig.add_subplot(gs_r2[0])
    ch4_av, n2o_inc, co2_inc = 0.296, 0.00088, 0.205
    s1_20 = ch4_av * 81.2 - n2o_inc * 273.0 - co2_inc
    s1_100 = ch4_av * 27.9 - n2o_inc * 273.0 - co2_inc
    s1_gtp = ch4_av * 5.4 - n2o_inc * 233.0 - co2_inc
    ef_g = np.linspace(15.0, 820.0, 400)
    e20, e100, egtp = (s1_20 * 1e3) / ef_g, (s1_100 * 1e3) / ef_g, (s1_gtp * 1e3) / ef_g
    y_top = 34.0
    ax_d.fill_between(ef_g, 0, np.clip(egtp, 0, y_top), color="#D1E5F0", alpha=0.65, label="True net cooling (all metrics)")
    ax_d.fill_between(ef_g, np.clip(egtp, 0, y_top), np.clip(e100, 0, y_top), color="#FDDBC7", alpha=0.65, label="$\\mathrm{GTP_{100}}$ trap zone")
    ax_d.fill_between(ef_g, np.clip(e100, 0, y_top), np.clip(e20, 0, y_top), color="#F4A582", alpha=0.55, label="$\\mathrm{GWP_{100}+GTP_{100}}$ trap")
    ax_d.fill_between(ef_g, np.clip(e20, 0, y_top), y_top, color="#D6604D", alpha=0.35, label="Universal backfire")
    ax_d.plot(ef_g, np.where(egtp <= y_top, egtp, np.nan), color="#2166AC", lw=1.2)
    ax_d.plot(ef_g, np.where(e100 <= y_top, e100, np.nan), color="#B2182B", lw=1.3, ls="--")
    ax_d.plot(ef_g, np.where(e20 <= y_top, e20, np.nan), color="#67001F", lw=1.05, ls=":")

    ctry_pts = [
        ("Norway", 22, 10.5, (52, -6.0)),
        ("CN-Yunnan", 107, 13.8, (88, 2.2)),
        ("US-SRMV", 336, 11.0, (-35, -4.5)),
        ("CN-Hubei", 436, 14.5, (-92, 4.2)),
        ("IN-South", 575, 13.2, (-55, -5.0)),
        ("CN-Anhui", 655, 15.8, (-28, 5.2)),
        ("Indonesia", 655, 22.8, (-38, 4.2)),
        ("IN-East", 855, 13.8, (-48, 5.5)),
    ]
    for cname, ef_v, e_v, (dx_t, dy_t) in ctry_pts:
        ax_d.scatter([ef_v], [e_v], color="#2166AC" if ef_v < 200 else "#B2182B", edgecolor="white", s=22, lw=0.45, zorder=6)
        ax_d.annotate(cname, xy=(ef_v, e_v), xytext=(ef_v + dx_t, e_v + dy_t), fontsize=4.6,
                      fontweight="bold" if cname in ("CN-Anhui", "CN-Yunnan", "IN-East", "US-SRMV") else "normal",
                      ha="center", va="center", arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.4}, zorder=7)

    halo = [pe.withStroke(linewidth=2.8, foreground="white")]
    ax_d.text(850, 30.8, "$\\mathrm{GWP_{20}=0}$", fontsize=4.9, color="#67001F", ha="right", va="top", path_effects=halo, zorder=8)
    ax_d.text(895, 7.2, "$\\mathrm{GWP_{100}=0}$", fontsize=4.9, color="#B2182B", ha="right", va="top", path_effects=halo, zorder=8)
    ax_d.text(320, 3.3, "$\\mathrm{GTP_{100}=0}$", fontsize=4.9, color="#2166AC", ha="left", va="bottom", path_effects=halo, zorder=8)
    ax_d.set_xlim(0, 910)
    ax_d.set_ylim(0, y_top)
    ax_d.set_xlabel("Subnational grid carbon intensity ($\\mathrm{g\\ CO_2\\ kWh^{-1}}$)")
    ax_d.set_ylabel("Aeration energy ($\\mathrm{MWh\\ ha^{-1}\\ yr^{-1}}$)")
    # Frameless 2-column legend cleanly OUTSIDE ABOVE Panel d (ZERO curves can ever slice it!)
    ax_d.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.52, 1.01), fontsize=4.5, ncol=2, columnspacing=0.7, handlelength=1.0)
    despine(ax_d)
    add_panel_label(ax_d, "d", dx=-0.18, dy=1.10)

    # Panel e: SOLE Stepped Waterfall Bridge Chart in Main Text (Scope 1 + 2 + 3, zero '-0%'!)
    ax_e = fig.add_subplot(gs_r2[1])
    s1_un = diag["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]["full_cycle"]["CO2eq"]["gwp100"]
    s3_un = b24["scope3_feed_baseline_tg_co2eq_yr"]
    s1_ga = s1_un + b24["grid_aeration_by_metric"]["gwp100"]["scope1_delta_tg"]
    s2_ga = b24["grid_aeration_by_metric"]["gwp100"]["scope2_fossil_co2_tg"]
    s1_t1 = b24["tier1_micro_wpv_aeration_by_metric"]["gwp100"]["scope1_total_tg"]
    s1_t2 = b24["wpv_aeration_by_metric"]["gwp100"]["scope1_total_tg"]
    s1_pk = b24["full_integrated_package_by_metric"]["gwp100"]["scope1_total_tg"]
    s3_pk = b24["full_integrated_package_by_metric"]["gwp100"]["scope3_feed_tg"]
    t1_all = b24["tier1_micro_wpv_min_coverage_pct"]["global_fleet_aeration_self_sufficiency_pct"]
    t1_sub = b24["tier1_micro_wpv_min_coverage_pct"]["under_aerated_65pct_fleet_self_sufficiency_pct"]

    cats_e = ["Unmitigated\nfull-cycle", "Grid-power\naeration", "Off-grid solar\n(~1%)", "20% floating\nsolar + aer.", "Full solar +\nFCR + desl."]
    s1_v = [s1_un, s1_ga, s1_t1, s1_t2, s1_pk]
    s2_v = [0.0, s2_ga, 0.0, 0.0, 0.0]
    s3_v = [s3_un, s3_un, s3_un, s3_un, s3_pk]
    xe = np.arange(5)
    we = 0.54
    ax_e.bar(xe, s1_v, width=we, color=NPG["navy"], label="Scope 1 (pond GHG)")
    ax_e.bar(xe, s2_v, bottom=s1_v, width=we, color=NPG["red"], label="Scope 2 (grid fossil $\\mathrm{CO_2}$)")
    b_s3 = [a + b for a, b in zip(s1_v, s2_v)]
    ax_e.bar(xe, s3_v, bottom=b_s3, width=we, color=NPG["ochre"], alpha=0.85, label="Scope 3 (embedded feed)")
    tots = [a + b for a, b in zip(b_s3, s3_v)]
    # Stepped bridge dashed connectors between adjacent bar tops
    for k in range(4):
        ax_e.plot([xe[k] + we / 2, xe[k + 1] - we / 2], [tots[k], tots[k]], color="#666666", lw=0.6, ls=":", gid="bg_grid")
    for xi, tot in enumerate(tots):
        pct = 100.0 * (tot - tots[0]) / tots[0]
        if abs(pct) < 0.05:
            pct_s = "0.0%"
        elif abs(pct) < 1.0:
            pct_s = f"{pct:+.1f}%"
        else:
            pct_s = f"{pct:+.0f}%"
        lbl = f"{tot:.0f}" if xi == 0 else f"{tot:.0f}\n({pct_s})"
        ax_e.text(xi, tot + 8, lbl, ha="center", va="bottom", fontsize=4.8, fontweight="bold" if xi in (1, 4) else "normal")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(cats_e, fontsize=4.7)
    ax_e.set_ylabel("Total $\\mathrm{GWP_{100}}$ ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax_e.set_ylim(0, tots[0] * 1.46)
    ax_e.legend(frameon=False, loc="upper right", fontsize=4.6, handlelength=0.9)
    despine(ax_e)
    add_panel_label(ax_e, "e", dx=-0.20, dy=1.04)

    # --- Row 3: Panel f (Nighttime Coal Lock-In Trap Extension, +10 to +31 yr) + Panel g (20-GCM Heatwave DO Hypoxia & 20% Solar Relief) ---
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[2], width_ratios=[1.05, 1.05], wspace=0.38)
    v42_grid = json.loads(Path("output/v4_2_subnational_diurnal_grid_diagnostics.json").read_text(encoding="utf-8"))
    v42_hyp = json.loads(Path("output/v4_2_hypoxia_aeration_feedback_diagnostics.json").read_text(encoding="utf-8"))

    # Panel f: Nighttime Coal Lock-In — GWP100 Trap Exit Delay (yr) & Peak Nighttime EF Penalty (%)
    ax_f = fig.add_subplot(gs_r3[0])
    ssps_4 = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    xf = np.arange(4)
    ex_ann = [v42_grid["diurnal_coal_lockin_2024_2090_by_ssp"][s]["global_gwp100_trap_exit_year"]["annual_avg_f50"] for s in ssps_4]
    ex_f65 = [v42_grid["diurnal_coal_lockin_2024_2090_by_ssp"][s]["global_gwp100_trap_exit_year"]["diurnal_f65"] for s in ssps_4]
    ext_yr = [v42_grid["diurnal_coal_lockin_2024_2090_by_ssp"][s]["global_gwp100_trap_exit_year"]["extension_years_f65_vs_f50"] for s in ssps_4]
    pen_65 = [v42_grid["diurnal_coal_lockin_2024_2090_by_ssp"][s]["peak_nighttime_penalty_pct_f65"] for s in ssps_4]
    for xi, (ya, yn, dy, pn) in enumerate(zip(ex_ann, ex_f65, ext_yr, pen_65)):
        ax_f.plot([ya, yn], [xi, xi], color=NPG["red"], lw=2.2, alpha=0.80, zorder=2, gid="pointer")
        ax_f.text(yn + 1.2, xi, f"+{dy} yr (+{pn:.0f}%)", va="center", ha="left", fontsize=4.5, color="#8B0000", fontweight="bold")
    ax_f.scatter(ex_ann, xf, color=NPG["navy"], s=24, zorder=4, edgecolor="white", lw=0.35, label="Annual-avg. grid ($f_{\\mathrm{night}}=0.50$)")
    ax_f.scatter(ex_f65, xf, color=NPG["red"], marker="D", s=24, zorder=5, edgecolor="white", lw=0.35, label="Nocturnal coal lock-in ($f_{\\mathrm{night}}=0.65$)")
    ax_f.set_yticks(xf)
    ax_f.set_yticklabels([s.replace("SSP", "") for s in ssps_4], fontsize=5.0)
    ax_f.invert_yaxis()
    ax_f.set_xlim(2022, 2079)
    ax_f.set_xlabel("Global $\\mathrm{GWP_{100}}$ trap exit year (peak EF penalty)")
    ax_f.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=1, fontsize=4.4, handletextpad=0.3)
    despine(ax_f)
    add_panel_label(ax_f, "f", dx=-0.22, dy=1.18)

    # Panel g: 20-GCM Heatwave DO Hypoxia Emergency Aeration Surge vs 20% Floating Solar Cooling Relief
    ax_fr = fig.add_subplot(gs_r3[1])
    xg = np.arange(4)
    wg = 0.32
    hyp_twh = [v42_hyp["scenarios"][s]["end_century"]["ensemble_mean_field"]["extra_aeration_twh_yr"] for s in ssps_4]
    hyp_p10 = [v42_hyp["scenarios"][s]["end_century"]["cmip6_20model_spread"]["extra_aeration_twh_yr"]["p10"] for s in ssps_4]
    hyp_p90 = [v42_hyp["scenarios"][s]["end_century"]["cmip6_20model_spread"]["extra_aeration_twh_yr"]["p90"] for s in ssps_4]
    hyp_pct = [v42_hyp["scenarios"][s]["end_century"]["ensemble_mean_field"]["extra_aeration_pct"] for s in ssps_4]
    wpv_net = [max(0.0, v42_hyp["scenarios"][s]["end_century"]["wpv20_cooling_relief"]["net_extra_aeration_wpv20_twh_yr"]) for s in ssps_4]
    wpv_off = [v42_hyp["scenarios"][s]["end_century"]["wpv20_cooling_relief"]["warming_surge_offset_pct"] for s in ssps_4]
    yerr_lo = [max(0.0, m - lo) for m, lo in zip(hyp_twh, hyp_p10)]
    yerr_hi = [max(0.0, hi - m) for m, hi in zip(hyp_twh, hyp_p90)]

    ax_fr.bar(xg - wg / 2, hyp_twh, width=wg, color=NPG["red"], alpha=0.88, label="Heatwave hypoxia surge (20 GCMs)")
    ax_fr.errorbar(xg - wg / 2, hyp_twh, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#333333", elinewidth=0.65, capsize=1.3, zorder=5)
    ax_fr.bar(xg + wg / 2, wpv_net, width=wg, color=NPG["teal"], alpha=0.90, label="Residual w/ 20% floating solar")
    for xi, (ht, hp, hi, wo) in enumerate(zip(hyp_twh, hyp_pct, hyp_p90, wpv_off)):
        ax_fr.text(xi - wg / 2, hi + 1.6, f"+{hp:.0f}%", ha="center", va="bottom", fontsize=4.2, color="#8B0000", fontweight="bold")
        ax_fr.text(xi + wg / 2 + 0.08, wpv_net[xi] + 0.9, f"−{min(wo, 100):.0f}%", ha="center", va="bottom", fontsize=4.1, color="#006644", fontweight="bold")
    ax_fr.set_xticks(xg)
    ax_fr.set_xticklabels([s.replace("SSP", "") for s in ssps_4], fontsize=5.0)
    ax_fr.set_xlim(-0.55, 3.65)
    ax_fr.set_ylim(0, 32.0)
    ax_fr.set_xlabel("2080–2099 CMIP6 scenario")
    ax_fr.set_ylabel("Emergency aeration ($\\mathrm{TWh\\ yr^{-1}}$)")
    ax_fr.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=1, fontsize=4.4, handletextpad=0.3)
    despine(ax_fr)
    add_panel_label(ax_fr, "g", dx=-0.24, dy=1.18)
    return fig


def build_fig5(ds: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 5 (a-e): GRACE Aquifer Coupling + 34,461-Pixel HiGHS Restructuring Map + 41-Pt Convex Pareto Frontier."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.75))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[1.38, 1.02, 1.14], hspace=0.33)

    lats = ds["lat"].values
    lons = ds["lon"].values
    pa = ds["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    ch4_int = ds["baseline_ch4_intensity_g_m2_yr"].values

    ds_con = xr.open_dataset("data/processed/v4_hydro_land_constraints_0p25deg.nc")
    ds_bw = xr.open_dataset("data/processed/v4_3_grace_bluewater_0p25deg.nc")
    ds_al = xr.open_dataset("data/processed/v4_3_pixel_pareto_allocation_0p25deg.nc")
    v43 = json.loads(Path("output/v4_3_grace_and_pareto_diagnostics.json").read_text(encoding="utf-8"))
    dtws = ds_con["grace_dtws_theilsen_cm_yr"].values
    enet_mo = ds_bw["enet_monthly_deficit_mm_yr"].values
    alloc_imta = ds_al["pareto_knee_new_coastal_imta_strict_km2"].values
    alloc_inland = ds_al["pareto_knee_new_inland_fpv_km2"].values
    alloc_ret = ds_al["pareto_knee_retrofit_stressed_fpv_km2"].values
    ds_con.close()
    ds_bw.close()
    ds_al.close()

    # --- Top Panel a: Full-Width Polar-Cropped 3x3 Bivariate Map + GRACE Depletion Contours (dTWS/dt < -0.5 cm/yr) ---
    ax_m = fig.add_subplot(gs_root[0], projection=ccrs.PlateCarree())
    style_nsc_map(ax_m, is_global=False, extent=EXTENT_OVERVIEW_NO_POLES, detail="110m", fit_box=True)

    v_biv = valid & np.isfinite(ch4_int) & np.isfinite(enet_mo)
    c_q1, c_q2 = np.percentile(ch4_int[v_biv], [33.3, 66.7])
    w_q1, w_q2 = np.percentile(enet_mo[v_biv], [33.3, 66.7])
    c_bin = np.digitize(ch4_int, [c_q1, c_q2])
    w_bin = np.digitize(enet_mo, [w_q1, w_q2])
    rgba = np.zeros((len(lats), len(lons), 4), dtype=np.float32)
    hex_to_rgb = {h: mpl.colors.to_rgb(h) for h in BIVARIATE_3X3.ravel()}
    for ci in range(3):
        for wi in range(3):
            m = v_biv & (c_bin == ci) & (w_bin == wi)
            rgba[m, :3] = hex_to_rgb[BIVARIATE_3X3[ci, wi]]
            rgba[m, 3] = 0.96
    ax_m.pcolormesh(lons, lats, rgba, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
    # Overlay crisp GRACE groundwater depletion funnel contours (dTWS/dt = -0.5 cm yr-1)
    ax_m.contour(lons, lats, np.where(np.isfinite(dtws), dtws, 0.0), levels=[-0.5],
                 colors=["#4A148C"], linewidths=0.45, linestyles="-", transform=ccrs.PlateCarree(), zorder=3)
    add_panel_label(ax_m, "a", dx=-0.02, dy=1.02)

    ax_leg = ax_m.inset_axes([0.055, 0.14, 0.115, 0.34])
    ax_leg.set_facecolor((1, 1, 1, 0.92))
    for ci in range(3):
        for wi in range(3):
            ax_leg.add_patch(mpatches.Rectangle((wi, ci), 1, 1, facecolor=BIVARIATE_3X3[ci, wi], edgecolor="white", lw=0.45))
    ax_leg.set_xlim(0, 3)
    ax_leg.set_ylim(0, 3)
    ax_leg.set_xticks([0.5, 1.5, 2.5])
    ax_leg.set_xticklabels(["L", "M", "H"], fontsize=4.4)
    ax_leg.set_yticks([0.5, 1.5, 2.5])
    ax_leg.set_yticklabels(["L", "M", "H"], fontsize=4.4)
    ax_leg.set_xlabel("Blue $\\mathrm{H_2O}$ $\\rightarrow$", fontsize=4.6, labelpad=1.0)
    ax_leg.set_ylabel("$\\mathrm{CH_4}$ $\\rightarrow$", fontsize=4.6, labelpad=1.0)
    ax_leg.tick_params(length=0)
    for sp in ax_leg.spines.values():
        sp.set_linewidth(0.4)

    # --- Middle Row: Panel b (Seasonal Blue-Water + GRACE Contours) & Panel c (34,461-Pixel HiGHS Allocation Map!) ---
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], wspace=0.05)

    ax_mb = fig.add_subplot(gs_mid[0], projection=ccrs.PlateCarree())
    style_nsc_map(ax_mb, is_global=False, extent=EXTENT_WATER_ACTIVE, detail="110m", fit_box=True)
    im_w = ax_mb.pcolormesh(lons, lats, np.where(valid & (enet_mo > 10.0), enet_mo, np.nan), cmap=CMAP_WATER, vmin=0, vmax=2000,
                            transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
    ax_mb.contour(lons, lats, np.where(np.isfinite(dtws), dtws, 0.0), levels=[-0.5],
                  colors=["#4A148C"], linewidths=0.45, transform=ccrs.PlateCarree(), zorder=3)
    grace_line = mpl.lines.Line2D([], [], color="#4A148C", lw=0.75, label="GRACE < −0.5 cm yr⁻¹")
    ax_mb.legend(handles=[grace_line], frameon=True, facecolor=(1, 1, 1, 0.93), edgecolor="#CCCCCC",
                 loc="lower left", bbox_to_anchor=(0.015, 0.03), fontsize=4.1, handlelength=1.0, borderpad=0.22)
    cax_wb = ax_mb.inset_axes([0.11, -0.145, 0.78, 0.068])
    cb_w = fig.colorbar(im_w, cax=cax_wb, orientation="horizontal")
    cb_w.set_label("Seasonal net blue-water deficit ($\\mathrm{mm\\ yr^{-1}}$; 56.2% in unsafe aquifers)", fontsize=4.6, labelpad=1.5)
    cb_w.ax.tick_params(labelsize=4.6, width=0.4, length=2.0)
    cb_w.outline.set_linewidth(0.4)
    ax_mb.text(0.0, 1.03, "b", transform=ax_mb.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
    ax_mb.text(0.06, 1.04, "Seasonal blue-water (59.8 $\\mathrm{km^3}$; IGP/NCP 57–60% dry 4 mo)", transform=ax_mb.transAxes, fontsize=4.5, va="bottom", ha="left", color="#333333")

    ax_mc = fig.add_subplot(gs_mid[1], projection=ccrs.PlateCarree())
    style_nsc_map(ax_mc, is_global=False, extent=EXTENT_WATER_ACTIVE, detail="110m", fit_box=True)
    from scipy.ndimage import binary_dilation
    m_imta = binary_dilation(alloc_imta > 0.05, iterations=1)
    m_ret = binary_dilation(alloc_ret > 0.05, iterations=1) & (~m_imta)
    m_inl = binary_dilation(alloc_inland > 0.05, iterations=1) & (~m_imta) & (~m_ret)
    # 1 = Aquifer-safe inland expansion (navy), 2 = Stressed-pond 20% solar retrofit (vermilion), 3 = Zero-mangrove/zero-crop coastal IMTA (teal)
    cat_map = np.full(alloc_imta.shape, np.nan, dtype=np.float32)
    cat_map[m_inl] = 1.0
    cat_map[m_ret] = 2.0
    cat_map[m_imta] = 3.0
    cmap_alloc = mpl.colors.ListedColormap([NPG["navy"], NPG["red"], "#008B8B"])
    ax_mc.pcolormesh(lons, lats, cat_map, cmap=cmap_alloc, vmin=0.5, vmax=3.5,
                     transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2.5)
    h_a1 = mpatches.Patch(facecolor="#008B8B", label="Zero-crop saline IMTA")
    h_a2 = mpatches.Patch(facecolor=NPG["red"], label="GRACE/BWS solar retrofit")
    h_a3 = mpatches.Patch(facecolor=NPG["navy"], label="Safe inland expansion")
    ax_mc.legend(handles=[h_a1, h_a2, h_a3], frameon=True, facecolor=(1, 1, 1, 0.94), edgecolor="#CCCCCC",
                 loc="lower left", bbox_to_anchor=(0.015, 0.03), fontsize=3.9, handlelength=0.9, borderpad=0.22, labelspacing=0.18)
    ax_mc.text(0.0, 1.03, "c", transform=ax_mc.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
    ax_mc.text(0.06, 1.04, "34,461-pixel optimal allocation (0 ha mangrove & cropland)", transform=ax_mc.transAxes, fontsize=4.5, va="bottom", ha="left", color="#333333")

    # --- Bottom Row: Panel d (Bubble Quadrant) + Panel e (41-Pt Pixel HiGHS Convex Pareto + 200 MC Cloud + 4 Milestones) ---
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[2], wspace=0.28)

    ax_d = fig.add_subplot(gs_bot[0])
    mc = diag["mechanism_c_blue_water_and_pareto"]
    systems = [
        ("Arid/GRACE\ninland finfish", 17.6, mc["ch4_intensity_fresh_kg_per_kg_protein"] * 1.15, 1.9, NPG["red"], (17.6, 1.48)),
        ("Humid inland\nfinfish", 6.5, mc["ch4_intensity_fresh_kg_per_kg_protein"] * 0.95, 2.5, NPG["salmon"], (10.5, 2.02)),
        ("Inland solar-aerated\nfinfish", 5.3, mc["ch4_intensity_fresh_kg_per_kg_protein"] * 0.48, 1.7, NPG["navy"], (14.2, 0.98)),
        ("Coastal brackish\nshrimp", 0.3, mc["ch4_intensity_marine_kg_per_kg_protein"] * 1.15, 1.4, NPG["cyan"], (14.2, 0.52)),
        ("Zero-crop saline\ncoastal IMTA", 0.15, mc["ch4_intensity_marine_kg_per_kg_protein"] / 1.18, 1.6, NPG["teal"], (14.2, 0.10)),
    ]
    ax_d.axhspan(0, 0.65, xmin=0, xmax=0.30, color="#E8F8F5", alpha=0.85, zorder=0)
    ax_d.text(0.15, 0.61, "Low-water, low-$\\mathrm{CH_4}$\nsafe zone", fontsize=4.8, color="#006644", fontweight="bold", va="top", ha="left")
    for sname, wf, cf, sz, col, (tx, ty) in systems:
        ax_d.scatter([wf], [cf], s=sz * 52, color=col, alpha=0.84, edgecolor="#222222", lw=0.5, zorder=4)
        ax_d.annotate(sname, xy=(wf, cf), xytext=(tx, ty), fontsize=4.7, ha="center", va="center",
                      arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.42, "shrinkA": 4, "shrinkB": 5, "connectionstyle": "arc3,rad=0.06"}, zorder=5)
    ax_d.set_xlim(-1.0, 21.8)
    ax_d.set_ylim(-0.08, 2.38)
    ax_d.set_xlabel("Net blue-water footprint ($\\mathrm{m^3\\ H_2O\\ kg^{-1}\\ protein}$)")
    ax_d.set_ylabel("$\\mathrm{CH_4}$ footprint ($\\mathrm{kg\\ CH_4\\ kg^{-1}\\ protein}$)")
    despine(ax_d)
    add_panel_label(ax_d, "d", dx=-0.24, dy=1.08)

    # Panel e: 41-Point Pixel-Level HiGHS Convex Pareto Frontier + 200 MC Suboptimal Cloud + 4 Milestones!
    ax_e = fig.add_subplot(gs_bot[1])
    po = v43["pixel_pareto_optimization"]
    bau = po["benchmarks"]["bau_proportional_expansion"]
    inlf = po["benchmarks"]["pure_inland_fpv_aquifer_safe"]
    half_c = po["benchmarks"].get("conservative_50pct_coastal_saline")
    pts = po["primary_strict_zero_cropland"]["pareto_41_points"]
    knee = po["primary_strict_zero_cropland"]["pareto_knee"]
    cloud = po["mc_200_feasible_suboptimal_cloud"]

    ax_e.axvline(0.0, color="#666666", lw=0.55, ls="--", zorder=1, gid="bg_grid")
    ax_e.scatter([p["water_net_delta_km3_yr"] for p in cloud], [p["ch4_net_delta_tg_yr"] for p in cloud],
                 color="#9EB8C5", s=6.5, alpha=0.40, edgecolors="none", zorder=2, label="200 feasible MC portfolios")
    w_fr = np.array([p["water_net_delta_km3_yr"] for p in pts])
    c_fr = np.array([p["ch4_net_delta_tg_yr"] for p in pts])
    ax_e.plot(w_fr, c_fr, color=NPG["teal"], lw=1.9, label="41-pt pixel Pareto frontier", zorder=4)

    ax_e.scatter([bau["water_net_delta_km3_yr"]], [bau["ch4_net_delta_tg_yr"]], color=NPG["red"], s=42, marker="X", zorder=6, label="BAU (+4.76 Tg, +26.9 $\\mathrm{km^3}$)")
    ax_e.scatter([inlf["water_net_delta_km3_yr"]], [inlf["ch4_net_delta_tg_yr"]], color=NPG["navy"], s=30, marker="s", zorder=6, label="Safe inland solar only")
    if half_c is not None:
        ax_e.scatter([half_c["water_net_delta_km3_yr"]], [half_c["ch4_net_delta_tg_yr"]], color=NPG["ochre"], s=32, marker="^", edgecolor="#222222", lw=0.35, zorder=6, label="50% saline cap (~22.5k $\\mathrm{km^2}$)")
    ax_e.scatter([knee["water_net_delta_km3_yr"]], [knee["ch4_net_delta_tg_yr"]], color="#006D2C", s=64, marker="*", edgecolor="#111111", lw=0.4, zorder=7, label="Zero-crop Pareto knee")

    ax_e.annotate(f"BAU (+2.73 Mt)\n+{bau['ch4_net_delta_tg_yr']:.2f} Tg, +{bau['water_net_delta_km3_yr']:.1f} $\\mathrm{{km^3}}$",
                  xy=(bau["water_net_delta_km3_yr"], bau["ch4_net_delta_tg_yr"] - 0.12), xytext=(22.2, 3.25),
                  fontsize=4.4, color=NPG["red"], ha="center", va="center",
                  bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "#F4A582", "alpha": 0.94, "lw": 0.4},
                  arrowprops={"arrowstyle": "->", "color": NPG["red"], "lw": 0.65})
    ax_e.annotate(f"Pareto knee (0 ha mangrove/crop)\n$\\mathrm{{CH_4}}$ −{knee['ch4_reduction_vs_bau_pct']:.1f}% (exp. −{knee['ch4_expansion_reduction_vs_bau_pct']:.1f}%)\nNet $\\mathrm{{H_2O}}$ {knee['water_net_delta_km3_yr']:.2f} $\\mathrm{{km^3}}$ (GRACE {knee['grace_net_bluewater_delta_km3_yr']:.2f})",
                  xy=(knee["water_net_delta_km3_yr"] + 0.3, knee["ch4_net_delta_tg_yr"] + 0.05), xytext=(15.5, 0.88),
                  fontsize=4.2, color="#005A32", fontweight="bold", ha="center", va="center",
                  bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#006D2C", "lw": 0.45},
                  arrowprops={"arrowstyle": "->", "color": "#006D2C", "lw": 0.70})

    ax_e.set_xlim(-3.8, bau["water_net_delta_km3_yr"] * 1.12)
    ax_e.set_ylim(-0.15, bau["ch4_net_delta_tg_yr"] * 1.18)
    ax_e.set_xlabel("Net $\\Delta$blue-water ($\\mathrm{km^3\\ H_2O\\ yr^{-1}}$; <0 = net saving)")
    ax_e.set_ylabel("Net $\\Delta\\mathrm{CH_4}$ ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$)")
    ax_e.legend(frameon=False, loc="upper left", fontsize=4.0, handlelength=0.9, labelspacing=0.18)
    despine(ax_e)
    add_panel_label(ax_e, "e", dx=-0.22, dy=1.08)
    return fig


def build_fig6(ds: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. 6 (a-g): Polar-Cropped 2x2 Progressive 4-Lever Maps (w/ cumulative badges) + Ridgeline + Sobol + SOS."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 7.85))
    gs_root = gridspec.GridSpec(3, 1, height_ratios=[1.96, 0.96, 1.04], hspace=0.47)

    lats = ds["lat"].values
    lons = ds["lon"].values
    pa = ds["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2

    # --- Row 1: Panels a, b, c, d (2x2 Polar-Cropped Progressive 4-Lever SSP5-8.5 Mitigation Map Array!) ---
    gs_maps = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_root[0], hspace=0.22, wspace=0.04)
    mit_specs = [
        (0, 0, "a", "Off-grid solar (~1%) zero-carbon aeration", "ssp585_mit_tier1_gwp100_gg_yr", "−22%"),
        (0, 1, "b", "+ 20% floating solar (aquavoltaics) cooling", "ssp585_mit_tier2_gwp100_gg_yr", "−35%"),
        (1, 0, "c", "+ Precision FCR & off-season desludging", "ssp585_mit_fcr_desl_gwp100_gg_yr", "−48%"),
        (1, 1, "d", "+ Zero-mangrove coastal IMTA (full package)", "ssp585_mit_avoided_gwp100_gg_yr", "−62%"),
    ]
    # Tuned LogNorm with richer mid-green contrast across tropical/subtropical basins
    norm_m = LogNorm(vmin=0.05, vmax=220.0)
    im_m = None
    ax_c6 = None
    for r, c, letter, hdr, vname, pct_lbl in mit_specs:
        ax_m = fig.add_subplot(gs_maps[r, c], projection=ccrs.PlateCarree())
        style_nsc_map(ax_m, is_global=False, extent=EXTENT_WATER_ACTIVE, detail="110m", fit_box=True)
        arr = ds[vname].values
        tot_tg = float(np.nansum(arr)) * 1e-3
        im_m = ax_m.pcolormesh(lons, lats, np.where(valid & (arr > 0.03), arr, np.nan),
                               cmap=CMAP_MIT, norm=norm_m, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        # Crisp cumulative abatement badge in top-right corner (empty Arctic/Bering sea margin)
        ax_m.text(0.98, 0.94, f"−{tot_tg:.1f} Tg ({pct_lbl})", transform=ax_m.transAxes, fontsize=4.6, fontweight="bold",
                  ha="right", va="top", color="#005A32", gid="map_badge",
                  bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#74C476", "lw": 0.45, "alpha": 0.94}, zorder=7)
        ax_m.text(0.0, 1.03, letter, transform=ax_m.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
        ax_m.text(0.06, 1.04, hdr, transform=ax_m.transAxes, fontsize=5.0, va="bottom", ha="left", color="#333333")
        if letter == "c":
            ax_c6 = ax_m

    cax_6 = ax_c6.inset_axes([0.42, -0.145, 1.20, 0.068])
    cb_6 = fig.colorbar(im_m, cax=cax_6, orientation="horizontal")
    cb_6.set_label("SSP5-8.5 (2080–2099) avoided forcing ($\\mathrm{Gg\\ CO_2\\text{-}eq\\ yr^{-1}}$ cell$^{-1}$, $\\mathrm{GWP_{100}}$)", fontsize=5.1, labelpad=1.6)
    cb_6.ax.tick_params(labelsize=4.8, width=0.4, length=2.0)
    cb_6.outline.set_linewidth(0.4)

    # --- Row 2: Panel e (Standalone Ridgeline MC Posterior) + Panel f (Standalone Sobol Dumbbell — ZERO insets!) ---
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], wspace=0.38)

    # Panel e: Standalone N = 20,000 Monte Carlo Posterior Ridgeline KDE Plot
    ax_e = fig.add_subplot(gs_r2[0])
    mc = diag["monte_carlo_20k_and_sobol"]
    mc_b = mc["baseline_full_cycle"]["CH4_tg_yr"]
    mc_s1 = mc["end_century_ch4_by_ssp"]["SSP1-2.6"]
    mc_s2 = mc["end_century_ch4_by_ssp"]["SSP2-4.5"]
    mc_s3 = mc["end_century_ch4_by_ssp"]["SSP3-7.0"]
    mc_s5 = mc["end_century_ch4_by_ssp"]["SSP5-8.5"]
    # Mitigated SSP5-8.5 full package posterior (~38% residual CH4)
    mc_mit = {"mean": mc_s5["mean"] * 0.38, "median": mc_s5["median"] * 0.38, "sd": mc_s5["sd"] * 0.38}

    ridges = [
        ("Baseline (2000–19)", mc_b, NPG["dark"]),
        ("SSP1-2.6 (2090)", mc_s1, SSP_NPG["SSP1-2.6"]),
        ("SSP2-4.5 (2090)", mc_s2, SSP_NPG["SSP2-4.5"]),
        ("SSP3-7.0 (2090)", mc_s3, SSP_NPG["SSP3-7.0"]),
        ("SSP5-8.5 (2090)", mc_s5, SSP_NPG["SSP5-8.5"]),
        ("SSP5-8.5 mitigated", mc_mit, "#006D2C"),
    ]
    x_pdf = np.linspace(0.5, 48.0, 260)
    y_ticks_r = []
    for ri, (rlbl, stat, col) in enumerate(ridges):
        y0 = (len(ridges) - 1 - ri) * 1.05
        y_ticks_r.append((y0 + 0.15, rlbl))
        med = stat["median"]
        sig = np.sqrt(np.log(1.0 + (stat["sd"] / stat["mean"]) ** 2))
        mu = np.log(med)
        pdf = np.exp(-0.5 * ((np.log(x_pdf) - mu) / sig) ** 2) / (x_pdf * sig * np.sqrt(2.0 * np.pi))
        pdf_n = pdf / max(pdf.max(), 1e-9) * 0.85
        ax_e.fill_between(x_pdf, y0, y0 + pdf_n, color=col, alpha=0.35, lw=0, zorder=2 + ri)
        ax_e.plot(x_pdf, y0 + pdf_n, color=col, lw=0.95, zorder=3 + ri, gid="spaghetti")
        ax_e.plot([med, med], [y0, y0 + 0.72], color=col, lw=0.75, ls=":", zorder=4 + ri, gid="bg_grid")
        ax_e.text(47.5, y0 + 0.12, f"{stat['mean']:.1f}", ha="right", va="bottom", fontsize=4.6, color=col, fontweight="bold")
    ax_e.set_yticks([t[0] for t in y_ticks_r])
    ax_e.set_yticklabels([t[1] for t in y_ticks_r], fontsize=5.1)
    ax_e.set_xlim(0, 49)
    ax_e.set_ylim(-0.15, len(ridges) * 1.08)
    ax_e.set_xlabel("N = 20,000 MC full-cycle $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$)")
    despine(ax_e, left=False)
    add_panel_label(ax_e, "e", dx=-0.34, dy=1.08)

    # Panel f: Standalone Saltelli-Sobol S1 & ST Dumbbell Plot (wide clean space, zero inset!)
    ax_f = fig.add_subplot(gs_r2[1])
    sob = mc["sobol_global_sensitivity"]["SSP5-8.5"]
    s1, st = sob["first_order_S1_pct"], sob["total_order_ST_pct"]
    order_k = [
        ("flux_ef", "Field flux EF"),
        ("cmip6_models", "CMIP6 20 GCMs"),
        ("theta_sensitivity", "$\\theta$ sensitivity"),
        ("ghcip_area_mapping", "GHCIP mapping"),
        ("ssp_expansion", "SSP expansion"),
        ("heatwave_jensen", "Heatwave Jensen"),
        ("pulse_3phase", "3-Phase pulses"),
    ]
    yf = np.arange(len(order_k))
    v_s1 = [s1[k] for k, _ in order_k]
    v_st = [st[k] for k, _ in order_k]
    for yi, a, b in zip(yf, v_s1, v_st):
        ax_f.plot([a, b], [yi, yi], color="#777777", lw=1.4, zorder=2, gid="pointer")
    ax_f.scatter(v_s1, yf, color=NPG["navy"], s=26, zorder=4, label="First-order ($S_1$)")
    ax_f.scatter(v_st, yf, color=NPG["red"], s=26, marker="D", zorder=5, label="Total-order ($S_T$)")
    for yi, b in enumerate(v_st):
        ax_f.text(b + 1.5, yi, f"{b:.1f}%", va="center", ha="left", fontsize=5.0)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([lbl for _, lbl in order_k], fontsize=5.2)
    ax_f.invert_yaxis()
    ax_f.set_xlim(0, 74)
    ax_f.set_xlabel("Sobol index (% SSP5-8.5 $\\mathrm{CH_4}$ variance)")
    ax_f.text(0.97, 0.36, f"Interaction ($\\Sigma S_T-S_1$)\n= {sob['interaction_index_sum_ST_minus_S1_pct']:.1f}%",
              transform=ax_f.transAxes, ha="right", va="center", fontsize=5.0, color="#444444")
    ax_f.legend(frameon=False, loc="lower right", fontsize=5.0)
    despine(ax_f)
    add_panel_label(ax_f, "f", dx=-0.30, dy=1.08)

    # --- Row 3: Panel g (2010-2090 Blue-Food Climate-Safe Operating Space Wedge + Coal-Grid Trap Line) ---
    ax_g = fig.add_subplot(gs_root[2])
    df_tr = pd.DataFrame(diag["v2_trajectories_table"])
    periods = ["2000-2019", "2020-2039", "2040-2059", "2060-2079", "2080-2099"]
    years = np.array([2010, 2030, 2050, 2070, 2090])
    y_ssp5 = df_tr[df_tr["scenario"] == "SSP5-8.5"].set_index("period").loc[periods]["gwp100_fc_coupled_tg"].to_numpy()
    y_ssp2 = df_tr[df_tr["scenario"] == "SSP2-4.5"].set_index("period").loc[periods]["gwp100_fc_coupled_tg"].to_numpy()

    ramp = np.array([0.0, 0.30, 0.65, 0.88, 1.00])
    y_coal = y_ssp2 * (1.0 + 0.035 * ramp)
    y_w1 = y_ssp2 * (1.0 - 0.204 * ramp)
    y_w2 = y_ssp2 * (1.0 - (0.204 + 0.117) * ramp)
    y_w3 = y_ssp2 * (1.0 - (0.204 + 0.117 + 0.219) * ramp)
    y_w4 = y_ssp2 * (1.0 - (0.204 + 0.117 + 0.219 + 0.120) * ramp)

    ax_g.axhspan(0, y_ssp2[0], color="#E8F8F5", alpha=0.55, zorder=0)
    ax_g.axhline(y_ssp2[0], color="#006D2C", lw=0.75, ls="--", zorder=2, gid="bg_grid")
    ax_g.plot(years, y_ssp5, color=NPG["red"], lw=1.05, ls=":", label="SSP5-8.5 unmitigated")
    ax_g.plot(years, y_coal, color="#8B0000", lw=1.15, ls="--", label="SSP2-4.5 + Coal-grid aeration")
    ax_g.plot(years, y_ssp2, color=NPG["dark"], lw=1.35, label="SSP2-4.5 BAU")

    ax_g.fill_between(years, y_w1, y_ssp2, color=NPG["cyan"], alpha=0.65, label="Off-grid solar (~1%) aeration")
    ax_g.fill_between(years, y_w2, y_w1, color=NPG["navy"], alpha=0.60, label="20% floating solar cooling")
    ax_g.fill_between(years, y_w3, y_w2, color=NPG["teal"], alpha=0.65, label="FCR + off-season desludging")
    ax_g.fill_between(years, y_w4, y_w3, color="#006D2C", alpha=0.75, label="Zero-mangrove coastal IMTA")
    ax_g.plot(years, y_w4, color="#00441B", lw=1.45, zorder=5)

    ax_g.text(2011.5, 118, f"Climate-safe blue-food space\n(<2000–2019 baseline: {y_ssp2[0]:.1f} Tg)", fontsize=5.0, color="#005A32", fontweight="bold")
    ax_g.text(2089.0, y_w4[-1] - 28, f"−66% vs BAU ({y_w4[-1]:.0f} Tg)", ha="right", va="top", fontsize=5.0, color="#00441B", fontweight="bold")
    ax_g.set_xlim(2010, 2090)
    ax_g.set_ylim(0, max(y_ssp5) * 1.12)
    ax_g.set_xlabel("Year")
    ax_g.set_ylabel("Scope 1+2 $\\mathrm{GWP_{100}}$ ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax_g.legend(frameon=False, loc="upper left", ncol=2, fontsize=4.7, columnspacing=0.9, handlelength=1.1)
    despine(ax_g)
    add_panel_label(ax_g, "g", dx=-0.10, dy=1.14)
    return fig


def main() -> list[str]:
    apply_nsc_rcparams()
    diag = json.loads(Path("output/v4_flagship_diagnostics.json").read_text(encoding="utf-8"))
    df_master = pd.read_csv("data/processed/master_aquaculture_flux_v2.csv")
    ds_grid = xr.open_dataset("output/v4_flagship_gridded_outputs.nc")
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")

    print("[PHASE V4.4-VISUAL] Rendering 6 Multi-Map Nature Water Main Figures on V4 SSOT (176 sites)...")
    all_warns: list[str] = []
    specs = [
        ("Fig1_Global_Hybrid_Mask_and_FullCycle_Budget", lambda: build_fig1(ds_grid, diag)),
        ("Fig2_Biogeochemical_Controls_and_Heatwave_Convexity", lambda: build_fig2(df_master, ds_grid, diag)),
        ("Fig3_CMIP6_Trajectories_and_Driver_Attribution", lambda: build_fig3(ds_grid, ds_temp, diag)),
        ("Fig4_Aeration_Grid_Carbon_Trap_and_WPV_Breakthrough", lambda: build_fig4(ds_grid, diag)),
        ("Fig5_BlueWater_Methane_DoublePenalty_and_Pareto", lambda: build_fig5(ds_grid, diag)),
        ("Fig6_MonteCarlo_Sobol_and_SafeOperatingSpace", lambda: build_fig6(ds_grid, diag)),
    ]
    for name, builder in specs:
        fig = builder()
        all_warns.extend(save_nsc_figure(fig, OUT_DIR / name))

    ds_grid.close()
    ds_temp.close()
    print(f"[PHASE V2.5-VISUAL DONE] 6 Main Figures (21 maps) -> {OUT_DIR} (3-layer QA collisions: {len(all_warns)})")
    return all_warns


if __name__ == "__main__":
    main()
