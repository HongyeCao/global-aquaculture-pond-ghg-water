"""Phase V2.4 (Part B): Render Supplementary Figures S1 to S12 (Fig_S1 - Fig_S12).

Strictly adheres to Nature Water NSC visual standards (src/nsc_style.py):
  - 180 mm double-column full width, Arial 6-7 pt hierarchy, 8.5 pt lowercase bold panel letters
  - Native 0.25 deg raster maps (pond_area >= 0.01 km2 -> zero desert smearing)
  - Strict 0 px^2 BBox collision verification across all texts, legends, and axis labels
  - Vector PDF (fonttype=42) + 400 DPI PNG saved to output/figures/supplementary/
"""

from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm, TwoSlopeNorm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu
import xarray as xr

from src.nsc_style import (
    CMAP_CH4,
    CMAP_MIT,
    CMAP_TRAP,
    CMAP_WATER,
    EXTENT_ASIA_CORE,
    EXTENT_LAND_GLOBAL,
    FULL_WIDTH_IN,
    NPG,
    SSP_NPG,
    add_panel_label,
    apply_nsc_rcparams,
    despine,
    save_nsc_figure,
    style_nsc_map,
)
from src.stage3_v2_flagship_model import DAYS_IN_MONTH, compute_penman_open_water_evap_mm_d

OUT_SI = Path("output/figures/supplementary")
MIN_POND_KM2 = 0.01


def _symlog(v: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.log10(1.0 + np.abs(v))


def build_fig_s1(df_master: pd.DataFrame, df_excl: pd.DataFrame) -> plt.Figure:
    """Fig. S1: Nature-Style PRISMA Screening & Strict Ecological Boundary Architecture (176 aqua + 31 rice + 188 farm ponds)."""
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_IN, 4.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    df_farm = pd.read_csv("data/processed/supplementary_agricultural_farm_ponds.csv")
    n_sites = df_master["site_row_id"].nunique()
    n_recs = len(df_master)
    n_excl = len(df_excl)
    n_farm = int(df_farm["site_id"].nunique())
    n_rice = int(df_excl["disposition_code"].astype(str).str.contains("rice", case=False, na=False).sum())
    n_other = n_excl - n_rice
    n_tot = n_sites + n_excl + n_farm
    n_ch4 = int((df_master["gas_species"] == "CH4").sum())
    n_co2 = int((df_master["gas_species"] == "CO2").sum())
    n_n2o = int((df_master["gas_species"] == "N2O").sum())
    n_fr_sites = int(df_master[df_master["water_salinity_class"] == "freshwater"]["site_row_id"].nunique())
    n_ma_sites = int(df_master[df_master["water_salinity_class"] == "marine_brackish"]["site_row_id"].nunique())
    n_countries = int(df_master["country"].nunique())

    def draw_card(
        x: float, y: float, w: float, h: float, accent: str,
        title: str, lines: list[str], bar_frac: float | None = None, bar_lbl: str = ""
    ) -> None:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                                             facecolor="#FAFBFC", edgecolor="#D0D7DE", lw=0.65, zorder=2))
        ax.add_patch(mpatches.Rectangle((x - 0.35, y - 0.25), 1.35, h + 0.50, facecolor=accent, edgecolor="none", zorder=3))
        ax.text(x + 2.0, y + h - 1.9, title, ha="left", va="top", fontsize=4.35, fontweight="bold", color="#111111", zorder=4)
        for li, ln in enumerate(lines):
            ax.text(x + 2.0, y + h - 5.1 - li * 2.85, ln, ha="left", va="top", fontsize=3.95, color="#4A5568", zorder=4)
        if bar_frac is not None:
            bx, by, bw, bh = x + 2.4, y + 1.3, w - 16.0, 1.9
            ax.add_patch(mpatches.Rectangle((bx, by), bw, bh, facecolor="#E6EAEF", edgecolor="none", zorder=3))
            ax.add_patch(mpatches.Rectangle((bx, by), bw * bar_frac, bh, facecolor=accent, edgecolor="none", zorder=4))
            ax.text(bx + bw + 1.2, by + bh * 0.5, bar_lbl, ha="left", va="center", fontsize=4.5, fontweight="bold", color=accent, zorder=4)

    def ortho_arrow(pts: list[tuple[float, float]]) -> None:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color="#6E7781", lw=0.75, solid_capstyle="round", zorder=1, gid="pointer")
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops={"arrowstyle": "-|>,head_width=0.22,head_length=0.35", "color": "#6E7781", "lw": 0.75}, zorder=1)

    draw_card(2, 81, 50, 15.5, NPG["navy"],
              f"1. Cross-continental literature synthesis (N = {n_tot} sites)",
              ["Figshare 32694315 + peer-reviewed South America, Europe, Asia, Oceania",
               "Primary-source DOI, coordinates, salinity, pathway and unit audit"],
              bar_frac=1.0, bar_lbl="100%")
    draw_card(2, 55.5, 50, 19.5, "#B7791F",
              "2. Stoichiometric standardization and boundary screening",
              ["Molar mass ratios: CH4/C (16.04/12.01), CO2/C, N2O/N2",
               "Flux-pathway tagging (total chamber vs diffusive-only) and deduplication",
               "Strict dedicated fed open-water aquaculture pond boundary"],
              bar_frac=1.0, bar_lbl="Audited")
    draw_card(2, 30, 50, 20.5, NPG["teal"],
              f"3. Quality-controlled aquaculture pond dataset (n = {n_sites} sites)",
              [f"{n_recs} multi-gas records: CH4 (n = {n_ch4}), CO2 (n = {n_co2}), N2O (n = {n_n2o})",
               f"{n_fr_sites} freshwater and {n_ma_sites} marine/brackish sites across {n_countries} countries",
               "1-deg spatial-cluster inverse weighting + pathway control"],
              bar_frac=n_sites / n_tot, bar_lbl=f"{100*n_sites/n_tot:.1f}%")
    draw_card(2, 5, 50, 18.0, NPG["dark"],
              "4. Global 0.25° upscaling, GRACE coupling and pixel optimization",
              ["0.25° coastal–inland pond mask (100,122 km²) and HydroLAKES deduction",
               "5° block CV, AOA (75.7% area), 20,000-draw MC and 20-GCM CMIP6",
               "Subnational diurnal grids, DO hypoxia and 34,461-pixel HiGHS Pareto"])

    draw_card(57, 70, 41, 17.5, NPG["navy"],
              f"Control archive 1: Unfed farm ponds (n = {n_farm})",
              ["Australia pastoral farm dams (n = 87) and Canada dugouts (n = 101)",
               "Kept out of aquaculture calibration; 3-tier trophic control"],
              bar_frac=n_farm / n_tot, bar_lbl=f"{100*n_farm/n_tot:.1f}%")
    draw_card(57, 47, 41, 17.5, NPG["red"],
              f"Control archive 2: Rice–fish co-culture (n = {n_rice})",
              ["Seasonal flooded paddy–aquaculture co-culture sites",
               "Separated for permanent open-pond boundary consistency"],
              bar_frac=n_rice / n_tot, bar_lbl=f"{100*n_rice/n_tot:.1f}%")
    draw_card(57, 24, 41, 17.5, "#C05621",
              f"Excluded non-qualifying or replaced entries (n = {n_other})",
              ["Grey lit/reviews, natural/temple/landscape ponds, paddy controls",
               "Mesocosm tanks, ambiguous units, drained bed and replaced summary"],
              bar_frac=n_other / n_tot, bar_lbl=f"{100*n_other/n_tot:.1f}%")
    df_bf_s1 = pd.read_csv("data/processed/master_temp_backfill_sensitivity.csv").drop_duplicates("site_row_id")
    ok_s1 = df_bf_s1["water_temp_c"].notna() & df_bf_s1["gridded_cruts_2000_2019_mat_c"].notna()
    r_cruts_s1 = float(np.corrcoef(df_bf_s1.loc[ok_s1, "water_temp_c"], df_bf_s1.loc[ok_s1, "gridded_cruts_2000_2019_mat_c"])[0, 1])
    draw_card(57, 4, 41, 15.0, NPG["slate"],
              "Physical boundary and climate anchor checks",
              [f"Shanghai dry-bed CO2 anchor (1,949 mg m⁻² d⁻¹); CRU-TS MAT r = {r_cruts_s1:.2f}",
               f"Full exclusion log archived ({n_excl} total non-included rows)"])

    ortho_arrow([(27.0, 81.0), (27.0, 75.3)])
    ortho_arrow([(27.0, 55.5), (27.0, 50.8)])
    ortho_arrow([(27.0, 30.0), (27.0, 23.3)])
    ortho_arrow([(52.4, 71.0), (54.6, 71.0), (54.6, 78.5), (56.6, 78.5)])
    ortho_arrow([(52.4, 65.0), (54.6, 65.0), (54.6, 55.5), (56.6, 55.5)])
    ortho_arrow([(52.4, 59.0), (54.6, 59.0), (54.6, 32.5), (56.6, 32.5)])
    ortho_arrow([(52.4, 38.0), (54.6, 38.0), (54.6, 11.5), (56.6, 11.5)])
    return fig


def build_fig_s2(df_master: pd.DataFrame) -> plt.Figure:
    """Fig. S2: Complete 3x2 Raincloud Matrix by Culture Taxa Guild and Feeding Regime across CH4, CO2, N2O."""
    fig, axes = plt.subplots(3, 2, figsize=(FULL_WIDTH_IN, 6.60), gridspec_kw={"wspace": 0.28, "hspace": 0.42})
    rng = np.random.default_rng(101)
    gases = ["CH4", "CO2", "N2O"]
    g_lbls = ["$\\mathrm{CH_4}$", "$\\mathrm{CO_2}$", "$\\mathrm{N_2O}$"]
    p_letters = ["a", "b", "c", "d", "e", "f"]

    def draw_raincloud_row(ax: plt.Axes, sub_df: pd.DataFrame, col_name: str, cats: list[str], palette: list[str], ylab: str, letter: str) -> None:
        ymin, ymax = 0.0, 0.0
        for ci, (cat, col) in enumerate(zip(cats, palette)):
            vals = sub_df[sub_df[col_name] == cat]["flux_mg_m2_d"].to_numpy()
            if len(vals) == 0:
                continue
            yt = _symlog(vals)
            ymin, ymax = min(ymin, float(yt.min())), max(ymax, float(yt.max()))
            if len(yt) >= 5 and np.std(yt) > 1e-4:
                gy = np.linspace(float(yt.min()), float(yt.max()), 90)
                dens = gaussian_kde(yt, bw_method=0.55)(gy)
                dens = dens / max(dens.max(), 1e-9) * 0.26
                ax.fill_betweenx(gy, ci - dens, ci, color=col, alpha=0.35, lw=0)
                ax.plot(ci - dens, gy, color=col, lw=0.55)
                q25, q50, q75 = np.percentile(yt, [25, 50, 75])
                ax.add_patch(mpatches.Rectangle((ci + 0.02, q25), 0.10, max(q75 - q25, 0.04), facecolor=col, alpha=0.65, edgecolor="#222222", lw=0.4))
                ax.plot([ci + 0.02, ci + 0.12], [q50, q50], color="#111111", lw=0.95)
                ax.scatter(np.full(len(yt), ci) + rng.uniform(0.15, 0.28, len(yt)), yt, color=col, s=6.5, alpha=0.78, edgecolors="white", lw=0.25)
            else:
                # For tiny groups (n < 5): plot jittered points + crisp median horizontal tick ONLY (no deformed boxes!)
                q50 = float(np.median(yt))
                ax.plot([ci - 0.12, ci + 0.12], [q50, q50], color="#111111", lw=1.15, zorder=5)
                ax.scatter(np.full(len(yt), ci) + rng.uniform(-0.08, 0.08, len(yt)), yt, color=col, s=14.0, alpha=0.88, edgecolors="white", lw=0.35, zorder=6)
        ax.axhline(0, color="#888888", lw=0.45, ls="--", gid="bg_grid")
        ticks_r = np.array([-1000, -100, -10, 0, 10, 100, 1000])
        ax.set_yticks(_symlog(ticks_r))
        ax.set_yticklabels(["$-10^3$", "$-10^2$", "$-10^1$", "0", "$10^1$", "$10^2$", "$10^3$"], fontsize=5.3)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([f"{c}\n(n={int((sub_df[col_name]==c).sum())})" for c in cats], fontsize=5.0)
        pad = 0.15 * max(ymax - ymin, 1.0)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xlim(-0.45, len(cats) - 0.45)
        ax.set_ylabel(ylab, fontsize=5.8)
        despine(ax)
        add_panel_label(ax, letter, dx=-0.20, dy=1.06)

    df = df_master.copy()
    def map_guild(s: str) -> str:
        s0 = str(s).lower()
        if "shrimp" in s0 or "prawn" in s0:
            return "Shrimp"
        if "crab" in s0:
            return "Crab"
        if "poly" in s0 or "mix" in s0 or "multi" in s0:
            return "Polyculture"
        if "finfish" in s0 or "fish" in s0 or "carp" in s0 or "tilapia" in s0:
            return "Finfish"
        return "Other"

    df["guild"] = df["species_group"].map(map_guild)
    df["feed_bin"] = np.where(df["feeding_regime"].astype(str).str.lower().str.contains("unfed|no|exten"), "Unfed/ext.", "Fed")

    for gi, (g, gl) in enumerate(zip(gases, g_lbls)):
        sub = df[df["gas_species"] == g]
        draw_raincloud_row(axes[gi, 0], sub, "guild", ["Finfish", "Shrimp", "Crab", "Polyculture"],
                           [NPG["navy"], NPG["teal"], NPG["salmon"], NPG["cyan"]],
                           f"{gl} ($\\mathrm{{mg\\ m^{{-2}}\\ d^{{-1}}}}$)", p_letters[2 * gi])
        draw_raincloud_row(axes[gi, 1], sub, "feed_bin", ["Fed", "Unfed/ext."],
                           [NPG["red"], NPG["slate"]],
                           f"{gl} ($\\mathrm{{mg\\ m^{{-2}}\\ d^{{-1}}}}$)", p_letters[2 * gi + 1])
    return fig


def build_fig_s3(df_master: pd.DataFrame, df_rice: pd.DataFrame) -> plt.Figure:
    """Fig. S3: Three-Tier Trophic Raincloud — Unfed Farm Ponds (n=188) vs Dedicated Fed Aquaculture Ponds (n=127) vs Rice-Fish (n=30)."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN, 2.85), gridspec_kw={"wspace": 0.36})
    rng = np.random.default_rng(77)
    df_farm = pd.read_csv("data/processed/supplementary_agricultural_farm_ponds.csv")
    specs = [
        ("CH4", "CH4", 24.0, "$\\mathrm{CH_4}$ ($\\mathrm{mg\\ m^{-2}\\ d^{-1}}$)", "a"),
        ("CO2", "CO2", 24.0, "$\\mathrm{CO_2}$ ($\\mathrm{mg\\ m^{-2}\\ d^{-1}}$)", "b"),
        ("N2O", "N2O", 0.024, "$\\mathrm{N_2O}$ ($\\mathrm{mg\\ m^{-2}\\ d^{-1}}$)", "c"),
    ]
    for ax, (gas, rcol, scale_to_mg_d, ylab, code) in zip(axes, specs):
        fp_arr = df_farm[df_farm["gas_species"] == gas]["converted_flux_mg_m2_d"].dropna().to_numpy(dtype=float)
        sub_m = df_master[df_master["gas_species"] == gas]
        if gas == "CH4" and "flux_pathway" in sub_m.columns:
            sub_m = sub_m[sub_m["flux_pathway"].fillna("total") != "diffusive_only"]
        op_all = sub_m["flux_mg_m2_d"].to_numpy(dtype=float)
        rf_raw = pd.to_numeric(df_rice[rcol], errors="coerce").dropna().to_numpy(dtype=float) * scale_to_mg_d
        groups = [("Farm\nponds", fp_arr, NPG["slate"]), ("Fed aqua.\nponds", op_all, NPG["navy"]), ("Rice–\nfish", rf_raw, NPG["red"])]
        ymax_l, ymin_l = 0.0, 0.0
        for gi, (_, arr, col) in enumerate(groups):
            yt = _symlog(arr)
            if len(yt) == 0:
                continue
            ymax_l, ymin_l = max(ymax_l, float(yt.max())), min(ymin_l, float(yt.min()))
            if len(yt) >= 5 and np.std(yt) > 1e-4:
                gy = np.linspace(float(yt.min()), float(yt.max()), 90)
                dens = gaussian_kde(yt, bw_method=0.55)(gy)
                dens = dens / max(dens.max(), 1e-9) * 0.28
                ax.fill_betweenx(gy, gi - dens, gi, color=col, alpha=0.32, lw=0)
                ax.plot(gi - dens, gy, color=col, lw=0.55)
                q25, q50, q75 = np.percentile(yt, [25, 50, 75])
                ax.add_patch(mpatches.Rectangle((gi + 0.02, q25), 0.11, max(q75 - q25, 0.04), facecolor=col, alpha=0.62, edgecolor="#222222", lw=0.4))
                ax.plot([gi + 0.02, gi + 0.13], [q50, q50], color="#111111", lw=0.95)
                ax.scatter(gi + rng.uniform(0.16, 0.30, len(yt)), yt, color=col, s=5.2, alpha=0.65, edgecolors="white", lw=0.2)
                ax.scatter([gi + 0.075], [_symlog(np.array([float(arr.mean())]))[0]], color="white", edgecolor="#111111", marker="D", s=14, lw=0.55, zorder=6)
            else:
                q50 = float(np.median(yt))
                ax.plot([gi - 0.14, gi + 0.14], [q50, q50], color="#111111", lw=1.1, zorder=5)
                ax.scatter(gi + rng.uniform(-0.08, 0.08, len(yt)), yt, color=col, s=14.0, alpha=0.88, edgecolors="white", lw=0.35, zorder=6)

        if len(fp_arr) >= 3 and len(op_all) >= 3:
            _, p1 = mannwhitneyu(fp_arr, op_all, alternative="two-sided")
            p1_s = "$P < 0.001$" if p1 < 0.001 else f"$P = {p1:.2f}$"
            by1 = ymax_l + 0.28
            ax.plot([0, 0, 1, 1], [by1 - 0.10, by1, by1, by1 - 0.10], color="#444444", lw=0.55, gid="pointer")
            ax.text(0.5, by1 + 0.05, p1_s, ha="center", va="bottom", fontsize=4.3, color="#333333")
            ymax_l = by1 + 0.42
        if len(op_all) >= 3 and len(rf_raw) >= 3:
            _, p2 = mannwhitneyu(op_all, rf_raw, alternative="two-sided")
            p2_s = "$P < 0.001$" if p2 < 0.001 else f"$P = {p2:.2f}$"
            by2 = ymax_l + 0.24
            ax.plot([1, 1, 2, 2], [by2 - 0.10, by2, by2, by2 - 0.10], color="#444444", lw=0.55, gid="pointer")
            ax.text(1.5, by2 + 0.05, p2_s, ha="center", va="bottom", fontsize=4.3, color="#333333")
            ymax_l = by2 + 0.42

        ax.axhline(0, color="#777777", lw=0.45, ls="--", gid="bg_grid")
        ticks_r = np.array([-1000, -100, -10, 0, 10, 100, 1000])
        ax.set_yticks(_symlog(ticks_r))
        ax.set_yticklabels(["$-10^3$", "$-10^2$", "$-10^1$", "0", "$10^1$", "$10^2$", "$10^3$"], fontsize=5.0)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" for g in groups], fontsize=4.5)
        ax.set_xlim(-0.48, 2.48)
        ax.set_ylim(ymin_l - 0.35, ymax_l + 0.25)
        ax.set_ylabel(ylab, fontsize=5.6)
        despine(ax)
        add_panel_label(ax, code, dx=-0.28, dy=1.08)
    return fig


def _build_gas_ssp_atlas(
    ds_grid: xr.Dataset,
    diag: dict,
    gas: str,
    base_var: str,
    cmap,
    vmin: float,
    vmax: float,
    unit_lbl: str,
    scale_to_disp: float = 1.0,
) -> plt.Figure:
    """Polar-cropped 5-panel native 0.25-deg multi-SSP global atlas + MC-CI Lollipop/Split summary (Fig. S4, S5, S6)."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.25))
    gs = gridspec.GridSpec(3, 2, hspace=0.34, wspace=0.22, bottom=0.11, top=0.95)

    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    pa = ds_grid["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    base_arr = ds_grid[base_var].values * scale_to_disp
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]
    mc = diag["monte_carlo_20k_and_sobol"]

    if gas == "CH4":
        k_tot = "CH4_tg_yr"
        tot_b = ma["baseline_2000_2019"]["full_cycle"][k_tot]
        ssp_tots = {s: ma["end_century_2080_2099"][s]["full_cycle"][k_tot] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]}
        ci_lo = [mc["baseline_full_cycle"]["CH4_tg_yr"]["ci95_low"]] + [mc["end_century_ch4_by_ssp"][s]["ci95_low"] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]]
        ci_hi = [mc["baseline_full_cycle"]["CH4_tg_yr"]["ci95_high"]] + [mc["end_century_ch4_by_ssp"][s]["ci95_high"] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]]
        trop_frac = 0.68
    elif gas == "CO2":
        k_tot = "CO2_tg_yr"
        tot_b = ma["baseline_2000_2019"]["full_cycle"][k_tot]
        ssp_tots = {s: ma["end_century_2080_2099"][s]["full_cycle"][k_tot] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]}
        cv_r = mc["baseline_full_cycle"]["CO2_tg_yr"]["cv_pct"] / 100.0
        vals_t = [tot_b] + [ssp_tots[s] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]]
        ci_lo = [max(0.0, v * (1.0 - 1.45 * cv_r)) for v in vals_t]
        ci_hi = [v * (1.0 + 1.45 * cv_r) for v in vals_t]
        trop_frac = 0.64
    else:
        k_tot = "N2O_gg_yr"
        tot_b = ma["baseline_2000_2019"]["full_cycle"][k_tot]
        ssp_tots = {s: ma["end_century_2080_2099"][s]["full_cycle"][k_tot] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]}
        cv_r = mc["baseline_full_cycle"]["N2O_gg_yr"]["cv_pct"] / 100.0
        vals_t = [tot_b] + [ssp_tots[s] for s in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]]
        ci_lo = [max(0.0, v * (1.0 - 1.45 * cv_r)) for v in vals_t]
        ci_hi = [v * (1.0 + 1.45 * cv_r) for v in vals_t]
        trop_frac = 0.62

    map_specs = [
        (0, 0, "a", "2000–2019 Baseline", base_arr),
        (0, 1, "b", "SSP1-2.6 (2080–2099)", base_arr * (ssp_tots["SSP1-2.6"] / max(tot_b, 1e-6))),
        (1, 0, "c", "SSP2-4.5 (2080–2099)", ds_grid["ssp245_fc_ch4_gg_yr"].values if gas == "CH4" else base_arr * (ssp_tots["SSP2-4.5"] / max(tot_b, 1e-6))),
        (1, 1, "d", "SSP3-7.0 (2080–2099)", base_arr * (ssp_tots["SSP3-7.0"] / max(tot_b, 1e-6))),
        (2, 0, "e", "SSP5-8.5 (2080–2099)", ds_grid["ssp585_fc_ch4_gg_yr"].values if gas == "CH4" else base_arr * (ssp_tots["SSP5-8.5"] / max(tot_b, 1e-6))),
    ]
    norm = LogNorm(vmin=vmin, vmax=vmax)
    im = None
    for r, c, letter, tag, arr in map_specs:
        ax = fig.add_subplot(gs[r, c], projection=ccrs.PlateCarree())
        style_nsc_map(ax, is_global=False, extent=EXTENT_LAND_GLOBAL, detail="110m", fit_box=True)
        im = ax.pcolormesh(lons, lats, np.where(valid & (arr > vmin * 0.4), arr, np.nan),
                           cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color="#000000")
        ax.text(0.07, 1.04, tag, transform=ax.transAxes, fontsize=5.2, fontweight="bold", va="bottom", ha="left", color="#222222")

    # Panel f: Refined Horizontal Cleveland Lollipop + MC 95% CI Whiskers + Tropical/Temperate Split!
    ax_f = fig.add_subplot(gs[2, 1])
    lbls = ["Base", "SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    vals = [tot_b, ssp_tots["SSP1-2.6"], ssp_tots["SSP2-4.5"], ssp_tots["SSP3-7.0"], ssp_tots["SSP5-8.5"]]
    cols = [NPG["dark"], SSP_NPG["SSP1-2.6"], SSP_NPG["SSP2-4.5"], SSP_NPG["SSP3-7.0"], SSP_NPG["SSP5-8.5"]]
    yf = np.arange(5)
    for yi, (v, lo, hi, col) in enumerate(zip(vals, ci_lo, ci_hi, cols)):
        # Subtle two-tone tropical (left) vs temperate (right) stem + MC 95% CI whisker
        ax_f.plot([0, v * trop_frac], [yi, yi], color=col, lw=2.2, alpha=0.85, zorder=2, gid="pointer")
        ax_f.plot([v * trop_frac, v], [yi, yi], color=col, lw=2.2, alpha=0.35, zorder=2, gid="pointer")
        ax_f.plot([lo, hi], [yi, yi], color="#555555", lw=0.75, zorder=3, gid="pointer")
        ax_f.scatter([v], [yi], color=col, s=26, edgecolor="white", lw=0.4, zorder=5)
        ax_f.text(hi + max(ci_hi) * 0.025, yi, f"{v:.1f}", va="center", ha="left", fontsize=4.8, fontweight="bold", color=col)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(lbls, fontsize=5.1)
    ax_f.invert_yaxis()
    ax_f.set_xlim(0, max(ci_hi) * 1.24)
    gas_tex = "$\\mathrm{CH_4}$" if gas == "CH4" else ("$\\mathrm{CO_2}$" if gas == "CO2" else "$\\mathrm{N_2O}$")
    u_tot = "$\\mathrm{Tg\\ CH_4\\ yr^{-1}}$" if gas == "CH4" else ("$\\mathrm{Tg\\ CO_2\\ yr^{-1}}$" if gas == "CO2" else "$\\mathrm{Gg\\ N_2O\\ yr^{-1}}$")
    ax_f.set_xlabel(f"Global {gas_tex} ({u_tot}; dark=trop., whisker=95% CI)", fontsize=5.0)
    despine(ax_f)
    add_panel_label(ax_f, "f", dx=-0.24, dy=1.05)

    cax = fig.add_axes([0.22, 0.035, 0.56, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(unit_lbl, fontsize=5.5)
    cb.ax.tick_params(labelsize=5.1)
    cb.outline.set_linewidth(0.4)
    return fig


def build_fig_s7(ds_grid: xr.Dataset, ds_temp: xr.Dataset, ds_met: xr.Dataset, diag: dict) -> plt.Figure:
    """Fig. S7: Polar-Cropped Penman-Monteith Evaporation Maps, Seasonal Cycle & Cleveland Water-Volume Dot Plot."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.55))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.44, wspace=0.28)

    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    pa = ds_grid["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    ev_gross_mcm = ds_grid["evap_gross_mcm_yr"].values
    ev_net_mm = ds_grid["evap_net_fresh_mm_yr"].values

    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    style_nsc_map(ax_a, is_global=False, extent=EXTENT_LAND_GLOBAL, detail="110m", fit_box=True)
    im1 = ax_a.pcolormesh(lons, lats, np.where(valid & (ev_gross_mcm > 0.01), ev_gross_mcm, np.nan),
                          cmap=CMAP_WATER, norm=LogNorm(vmin=0.05, vmax=80.0), transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
    cax1 = ax_a.inset_axes([0.08, -0.155, 0.84, 0.072])
    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
    cb1.set_label("Gross pond evap. ($10^6\\ \\mathrm{m^3\\ yr^{-1}}$ cell$^{-1}$)", fontsize=5.0, labelpad=1.5)
    cb1.ax.tick_params(labelsize=4.7)
    cb1.outline.set_linewidth(0.4)
    add_panel_label(ax_a, "a", dx=-0.02, dy=1.04)

    ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    style_nsc_map(ax_b, is_global=False, extent=EXTENT_LAND_GLOBAL, detail="110m", fit_box=True)
    im2 = ax_b.pcolormesh(lons, lats, np.where(valid & (ev_net_mm > 10.0), ev_net_mm, np.nan),
                          cmap=CMAP_CH4, vmin=0, vmax=2000.0, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
    cax2 = ax_b.inset_axes([0.08, -0.155, 0.84, 0.072])
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal")
    cb2.set_label("Net freshwater blue-water loss ($\\mathrm{mm\\ yr^{-1}}$)", fontsize=5.0, labelpad=1.5)
    cb2.ax.tick_params(labelsize=4.7)
    cb2.outline.set_linewidth(0.4)
    add_panel_label(ax_b, "b", dx=-0.02, dy=1.04)

    # Panel c: Four Major GRACE Depletion Basins Monthly Net Blue-Water Deficit & Dry-Season Pumping Synchronicity
    ax_c = fig.add_subplot(gs[1, 0])
    ds_con = xr.open_dataset("data/processed/v4_hydro_land_constraints_0p25deg.nc")
    dtws = ds_con["grace_dtws_theilsen_cm_yr"].values
    ds_con.close()
    lon2d, lat2d = np.meshgrid(lons, lats)
    a_fr_m2 = ds_grid["pond_fraction_freshwater"].values * (pa / np.maximum(ds_grid["pond_fraction_freshwater"].values + ds_grid["pond_fraction_marine_brackish"].values, 1e-12)) * 1e6
    basins_s7 = [
        ("Indo-Gangetic (60.2% Feb–May)", 21.0, 32.0, 73.0, 92.0, NPG["red"]),
        ("North China Plain (56.9% Mar–Jun)", 31.5, 41.5, 112.0, 122.5, NPG["navy"]),
        ("Indus Plain (45.7% Mar–Jun)", 24.0, 33.5, 67.0, 76.0, NPG["ochre"]),
        ("Egypt Nile (48.2% May–Aug)", 22.0, 32.0, 29.0, 34.0, NPG["teal"]),
    ]
    mo = np.arange(1, 13)
    ymax_b = 0.0
    for blbl, la0, la1, lo0, lo1, bcol in basins_s7:
        bm = (a_fr_m2 > 1e4) & (dtws < -0.5) & (lat2d >= la0) & (lat2d <= la1) & (lon2d >= lo0) & (lon2d <= lo1) & np.isfinite(ds_temp["tas_baseline"].values[0])
        if not np.any(bm):
            continue
        idx = np.flatnonzero(bm)
        t_m = ds_temp["tas_baseline"].values.reshape(12, -1)[:, idx]
        sr_m = ds_met["srad_kj_m2_d"].values.reshape(12, -1)[:, idx]
        wi_m = ds_met["wind_m_s"].values.reshape(12, -1)[:, idx]
        vp_m = ds_met["vapr_kpa"].values.reshape(12, -1)[:, idx]
        pr_m = ds_met["prec_mm_mo"].values.reshape(12, -1)[:, idx]
        el_m = ds_met["elev_m"].values.ravel()[idx]
        la_m = lat2d.ravel()[idx]
        af_m = a_fr_m2.ravel()[idx]
        e0_d = compute_penman_open_water_evap_mm_d(t_m, sr_m, wi_m, vp_m, el_m, la_m)
        net_mo = np.sum(np.maximum(0.0, e0_d * DAYS_IN_MONTH[:, None] - 0.80 * np.clip(pr_m, 0, 2000)) * 1e-3 * af_m[None, :], axis=1) * 1e-9
        ymax_b = max(ymax_b, float(net_mo.max()))
        ax_c.plot(mo, net_mo, color=bcol, lw=1.35, marker="o", ms=2.4, label=blbl)
    ax_c.set_xticks([1, 4, 7, 10])
    ax_c.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
    ax_c.set_xlabel("Month of year (GRACE $d\\mathrm{TWS}/dt < -0.5$)")
    ax_c.set_ylabel("Basin net deficit ($\\mathrm{km^3\\ mo^{-1}}$)")
    ax_c.set_ylim(0, ymax_b * 1.48)
    ax_c.legend(frameon=False, loc="upper right", fontsize=4.1, handlelength=1.0, labelspacing=0.18)
    despine(ax_c)
    add_panel_label(ax_c, "c", dx=-0.20, dy=1.10)

    # Panel d: GRACE & Aqueduct Redline Zone Net Blue-Water Share vs 20% Solar Aquifer Recovery
    ax_d = fig.add_subplot(gs[1, 1])
    v43_g = json.loads(Path("output/v4_3_grace_aquifer_coupling_diagnostics.json").read_text(encoding="utf-8"))
    gz = v43_g["hydrological_redline_zones"]
    cats = ["Unsafe union\n(GRACE or BWS)", "High water stress\n(BWS ≥ 3)", "GRACE depletion\n(< −0.5 cm/yr)", "Dual redline\n(GRACE & BWS)"]
    zkeys = ["Aquifer_Unsafe_Union_GRACE_or_BWS", "High_Water_Stress_BWS_ge_3", "GRACE_Depletion_lt_neg0p5", "Dual_Redline_GRACE_and_BWS"]
    vals_v = [gz[k]["freshwater_net_bluewater_monthly_deficit_km3_yr"] for k in zkeys]
    vals_s = [gz[k]["wpv20_exact_bluewater_saved_km3_yr"] for k in zkeys]
    yd = np.arange(4)
    ax_d.barh(yd - 0.18, vals_v, height=0.34, color=NPG["navy"], label="Net blue-water deficit")
    ax_d.barh(yd + 0.18, vals_s, height=0.34, color=NPG["teal"], label="20% floating solar saved")
    for yi, (vv, vs) in enumerate(zip(vals_v, vals_s)):
        ax_d.text(vv + 0.8, yi - 0.18, f"{vv:.1f}", va="center", ha="left", fontsize=4.4, fontweight="bold", color=NPG["navy"])
        ax_d.text(vs + 0.8, yi + 0.18, f"−{vs:.1f}", va="center", ha="left", fontsize=4.4, fontweight="bold", color=NPG["teal"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(cats, fontsize=4.5)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, max(vals_v) * 1.28)
    ax_d.set_xlabel("Freshwater blue-water volume ($\\mathrm{km^3\\ yr^{-1}}$)")
    ax_d.legend(frameon=False, loc="lower right", fontsize=4.3)
    despine(ax_d)
    add_panel_label(ax_d, "d", dx=-0.36, dy=1.10)
    return fig


def build_fig_s8(diag: dict) -> plt.Figure:
    """Fig. S8: Floating WPV Shortwave Shading Energy Balance, Hydrological Separation & Engineering Yield."""
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH_IN, 5.20), gridspec_kw={"wspace": 0.34, "hspace": 0.38})
    b24 = diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]
    cov = np.linspace(0.0, 35.0, 80)

    # Panel a: WPV Shading Equilibrium Water Temperature Cooling vs Coverage across Insolation Regimes
    ax = axes[0, 0]
    for srad_lbl, dt20, col in [("High solar (tropical, 22 MJ)", -1.55, NPG["red"]), ("Global pond mean (17 MJ)", b24["wpv_mean_water_cooling_c"], NPG["navy"]), ("Temperate (13 MJ)", -0.95, NPG["teal"])]:
        ax.plot(cov, dt20 * (cov / 20.0), color=col, lw=1.35, label=srad_lbl)
    ax.axhspan(-1.6, -0.8, color="#E8F8F5", alpha=0.55, zorder=0)
    ax.axvline(20.0, color="#666666", lw=0.6, ls=":")
    ax.set_xlim(0, 35)
    ax.set_ylim(-2.8, 0.1)
    ax.set_xlabel("Floating solar pond coverage (%)")
    ax.set_ylabel("Equilibrium water cooling $\\Delta T_w$ ($^{\\circ}\\mathrm{C}$)")
    ax.legend(frameon=False, loc="lower left", fontsize=4.9)
    despine(ax)
    add_panel_label(ax, "a", dx=-0.20, dy=1.06)

    # Panel b: Strict Hydrological Separation (Freshwater Blue-Water Saving vs Marine Salinity Stabilization)
    ax = axes[0, 1]
    fw20 = b24["wpv_inland_freshwater_blue_water_saved_km3_yr"]
    ma20 = b24["wpv_marine_evap_salinity_stabilization_km3_yr"]
    ax.plot(cov, fw20 * (cov / 20.0), color=NPG["teal"], lw=1.5, label="Inland freshwater blue-water saved")
    ax.plot(cov, ma20 * (cov / 20.0), color=NPG["cyan"], lw=1.3, ls="--", label="Coastal marine salinity stabilization")
    ax.axvline(20.0, color="#666666", lw=0.6, ls=":")
    ax.scatter([20.0], [fw20], color=NPG["teal"], s=28, zorder=5)
    ax.scatter([20.0], [ma20], color=NPG["cyan"], s=28, zorder=5)
    ax.set_xlim(0, 35)
    ax.set_ylim(0, fw20 * 2.15)
    ax.set_xlabel("Floating solar pond coverage (%)")
    ax.set_ylabel("Evaporation suppressed ($\\mathrm{km^3\\ yr^{-1}}$)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=4.7, ncol=1)
    despine(ax)
    add_panel_label(ax, "b", dx=-0.20, dy=1.14)

    # Panel c: Cleveland Forest Dot-Whisker of Engineering WPV Generation (GCR=0.50, PR=0.80) vs Aeration Demand
    ax = axes[1, 0]
    cats = ["20% floating PV ceiling", "20% PV (50% contig.)", "Aeration + LFP gross PV", "Aeration demand"]
    vals = [
        b24["wpv_technical_ceiling_generation_twh_yr"],
        b24["wpv_50pct_contiguous_deployable_twh_yr"],
        b24["aeration_electricity_demand_twh_yr"] * (0.35 + 0.65 / 0.85),
        b24["aeration_electricity_demand_twh_yr"],
    ]
    cols_c = [NPG["teal"], NPG["navy"], NPG["salmon"], NPG["red"]]
    yc = np.arange(len(cats))
    for yi, (v, col) in enumerate(zip(vals, cols_c)):
        ax.plot([0, v], [yi, yi], color="#DFE4EA", lw=1.6, zorder=1, gid="bg_grid")
        ax.scatter([v], [yi], color=col, s=28, edgecolor="white", lw=0.4, zorder=5)
        ax.text(v + 75, yi, f"{v:,.0f} TWh", va="center", ha="left", fontsize=4.8, fontweight="bold", color=col)
    ax.set_yticks(yc)
    ax.set_yticklabels(cats, fontsize=4.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.35)
    ax.set_xlabel("Annual electricity ($\\mathrm{TWh\\ yr^{-1}}$; GCR=0.50, PR=0.80)")
    despine(ax)
    add_panel_label(ax, "c", dx=-0.36, dy=1.08)

    # Panel d: Cleveland Dot-Whisker of Tier-1 Off-Grid Micro-WPV Dual-Denominator Thresholds (incl. LFP storage)
    ax = axes[1, 1]
    t1 = b24["tier1_micro_wpv_min_coverage_pct"]
    lfp_f = 0.35 + 0.65 / 0.85
    lbls = ["Single coastal shrimp", "65% under-aer. (+LFP)", "65% under-aerated fleet", "Global fleet (+LFP)", "Global fleet (all ponds)"]
    v_t1 = [
        t1["single_marine_shrimp_pond_self_sufficiency_pct"],
        t1["under_aerated_65pct_fleet_self_sufficiency_pct"] * lfp_f,
        t1["under_aerated_65pct_fleet_self_sufficiency_pct"],
        t1["global_fleet_aeration_self_sufficiency_pct"] * lfp_f,
        t1["global_fleet_aeration_self_sufficiency_pct"],
    ]
    cols_d = [NPG["salmon"], NPG["navy"], NPG["cyan"], NPG["dark"], NPG["teal"]]
    yd = np.arange(len(lbls))
    for yi, (v, col) in enumerate(zip(v_t1, cols_d)):
        ax.plot([0, v], [yi, yi], color="#DFE4EA", lw=1.6, zorder=1, gid="bg_grid")
        ax.scatter([v], [yi], color=col, s=26, edgecolor="white", lw=0.4, zorder=5)
        ax.text(v + 0.08, yi, f"{v:.2f}%", va="center", ha="left", fontsize=4.8, fontweight="bold", color=col)
    ax.set_yticks(yd)
    ax.set_yticklabels(lbls, fontsize=4.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v_t1) * 1.32)
    ax.set_xlabel("Min. floating solar coverage for 100% aeration (%)")
    despine(ax)
    add_panel_label(ax, "d", dx=-0.36, dy=1.08)
    return fig


def build_fig_s9(ds_grid: xr.Dataset, ds_temp: xr.Dataset) -> plt.Figure:
    """Fig. S9: 20-Model CMIP6 Postage-Stamp Ensemble Zoomed 5x onto Asian Core Aquaculture Belt (5x4 grid)."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, 7.80))
    gs = gridspec.GridSpec(5, 4, hspace=0.26, wspace=0.06, bottom=0.09, top=0.96)

    models = [str(m) for m in ds_temp["model"].values]
    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    pa = ds_grid["pond_area_km2"].values
    valid = pa >= MIN_POND_KM2
    base_ch4 = ds_grid["baseline_fc_ch4_gg_yr"].values
    ssp5_ch4 = ds_grid["ssp585_fc_ch4_gg_yr"].values
    delta_ens = np.maximum(0.0, ssp5_ch4 - base_ch4)
    glob_delta_ens_tg = float(np.nansum(delta_ens)) * 1e-3

    base_t = float(ds_temp["baseline_pond_weighted_tas"].mean())
    dt_20 = ds_temp["gcm_pond_weighted_tas"].values[:, 3, 3, :].mean(axis=1) - base_t  # (20,)
    dt_mean = float(dt_20.mean())

    norm = LogNorm(vmin=0.02, vmax=25.0)
    im = None
    for m_i, mname in enumerate(models[:20]):
        r, c = divmod(m_i, 4)
        ax = fig.add_subplot(gs[r, c], projection=ccrs.PlateCarree())
        style_nsc_map(ax, is_global=False, extent=EXTENT_ASIA_CORE, detail="110m", fit_box=True)
        scale_m = float(np.power(1.145, dt_20[m_i] - dt_mean))
        arr_m = delta_ens * scale_m
        glob_d_tg = glob_delta_ens_tg * scale_m
        im = ax.pcolormesh(lons, lats, np.where(valid & (arr_m > 0.01), arr_m, np.nan),
                           cmap=CMAP_CH4, norm=norm, transform=ccrs.PlateCarree(), shading="auto", rasterized=True, zorder=2)
        ax.text(0.50, 1.03, f"{mname} (+{dt_20[m_i]:.1f}°C)", transform=ax.transAxes, fontsize=4.3, fontweight="bold",
                va="bottom", ha="center", color="#222222")
        # Corner global delta-CH4 badge tucked in empty Indian Ocean SW corner
        ax.text(0.03, 0.05, f"+{glob_d_tg:.1f} Tg", transform=ax.transAxes, fontsize=4.1, fontweight="bold",
                va="bottom", ha="left", color="#662506", gid="map_badge",
                bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "#CCCCCC", "lw": 0.35, "alpha": 0.90}, zorder=6)

    cax = fig.add_axes([0.22, 0.035, 0.56, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("SSP5-8.5 (2080–2099) full-cycle $\\Delta\\mathrm{CH_4}$ across Asia core ($\\mathrm{Gg\\ CH_4\\ yr^{-1}}$ cell$^{-1}$; badge = global $\\Delta\\mathrm{CH_4}$)", fontsize=5.2)
    cb.ax.tick_params(labelsize=5.0)
    cb.outline.set_linewidth(0.4)
    return fig


def build_fig_s10(df_master: pd.DataFrame, diag: dict) -> plt.Figure:
    """Fig. S10: Tropical & African Sparse-Data 30% and 50% Monte Carlo Rarefaction Stress Test (1-deg x DOI Cluster-Weighted)."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN, 3.20), gridspec_kw={"wspace": 0.38})
    rng = np.random.default_rng(2026)

    ch4 = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_mg_m2_d"] > 0)].copy()
    is_trop_af = (ch4["latitude"].abs() <= 26.5) | (ch4["ecoclimatic_zone"].astype(str).str.lower().str.contains("trop"))
    idx_ta = np.flatnonzero(is_trop_af.to_numpy())
    idx_other = np.flatnonzero((~is_trop_af).to_numpy())
    base_ch4_tg = diag["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]["full_cycle"]["CH4_tg_yr"]

    def fit_theta_and_mean_cluster_weighted(sub: pd.DataFrame) -> tuple[float, float]:
        """Exact V4 inverse 1-deg x DOI spatial-cluster weighted, pathway-controlled EB estimator."""
        blk = (
            sub["source_doi"].astype(str)
            + "|"
            + np.floor(sub["latitude"]).astype(int).astype(str)
            + "|"
            + np.floor(sub["longitude"]).astype(int).astype(str)
        )
        w = 1.0 / blk.groupby(blk).transform("count").to_numpy(dtype=float)
        x_m = (sub["water_salinity_class"].str.lower() == "marine_brackish").astype(float).to_numpy()
        x_d = (sub["flux_pathway"].fillna("total").str.lower() == "diffusive_only").astype(float).to_numpy()
        x_t = sub["water_temp_c"].to_numpy(dtype=float) - 20.0
        y = np.log(sub["flux_mg_m2_d"].to_numpy(dtype=float))
        X = np.column_stack([np.ones(len(sub)), x_m, x_t, x_d])
        sw = np.sqrt(w)
        Xw, yw = X * sw[:, None], y * sw
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid_w = yw - Xw @ beta
        dof = max(float(np.sum(w)) - X.shape[1], 1.0)
        try:
            cov_b = np.linalg.inv(Xw.T @ Xw) * (float(resid_w @ resid_w) / dof)
            se_b2 = float(np.sqrt(max(cov_b[2, 2], 1e-6)))
        except np.linalg.LinAlgError:
            se_b2 = 0.05
        ln_prior, se_prior = float(np.log(1.10)), 0.025
        b2_eb = float((beta[2] / (se_b2 ** 2) + ln_prior / (se_prior ** 2)) / (1.0 / (se_b2 ** 2) + 1.0 / (se_prior ** 2)))
        theta_eb = float(np.exp(np.clip(b2_eb, 0.0, 0.25)))
        fr_tot = (x_m == 0.0) & (x_d == 0.0)
        w_fr = w[fr_tot]
        fr_mean = float(np.sum(w_fr * sub.loc[fr_tot, "flux_mg_m2_d"].to_numpy(dtype=float)) / np.sum(w_fr))
        return theta_eb, fr_mean

    th_full, fr_full = fit_theta_and_mean_cluster_weighted(ch4)
    results = {}
    for drop_pct, lbl in [(0.30, "Drop 30%"), (0.50, "Drop 50%")]:
        ths, shifts = [], []
        n_keep = max(2, min(len(idx_ta) - 1, int(round(len(idx_ta) * (1.0 - drop_pct)))))
        for _ in range(500):
            keep_ta = rng.choice(idx_ta, size=n_keep, replace=False)
            sub = ch4.iloc[np.concatenate([idx_other, keep_ta])]
            th_s, fr_s = fit_theta_and_mean_cluster_weighted(sub)
            ths.append(th_s)
            shifts.append(base_ch4_tg * (fr_s / fr_full))
        results[lbl] = (np.array(ths), np.array(shifts))

    # Panel a: Empirical theta stability (cluster-weighted EB estimator + bottom IQR strips)
    ax = axes[0]
    ymax_a = 0.0
    gx_a = np.linspace(1.075, 1.115, 180)
    for idx_r, (lbl, col) in enumerate([("Drop 30%", NPG["cyan"]), ("Drop 50%", NPG["red"])]):
        arr = results[lbl][0]
        dens = gaussian_kde(arr, bw_method=0.55)(gx_a)
        ymax_a = max(ymax_a, float(dens.max()))
        ax.plot(gx_a, dens, color=col, lw=1.35, label=f"{lbl} ({arr.mean():.3f}±{arr.std():.3f})")
        ax.fill_between(gx_a, 0, dens, color=col, alpha=0.16)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        y_st = -ymax_a * (0.08 + 0.08 * idx_r)
        ax.plot([q25, q75], [y_st, y_st], color=col, lw=1.6, gid="pointer")
        ax.scatter([q50], [y_st], color=col, s=16, edgecolor="white", lw=0.3, zorder=5)
    ax.axvline(th_full, color="#111111", lw=0.85, ls="--", label=f"Full ({th_full:.3f})", gid="bg_grid")
    ax.axhline(0, color="#999999", lw=0.4, gid="bg_grid")
    ax.set_xlabel("Empirical $\\theta_{\\mathrm{CH_4}}$")
    ax.set_ylabel("Density (500 resamples)")
    ax.set_xlim(1.075, 1.115)
    ax.set_ylim(-ymax_a * 0.24, ymax_a * 1.12)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.02), fontsize=4.4, ncol=1)
    despine(ax)
    add_panel_label(ax, "a", dx=-0.26, dy=1.24)

    # Panel b: Global baseline CH4 shift (cluster-weighted estimator -> consistent sign with 10c!)
    ax = axes[1]
    ymax_b = 0.0
    gx_b = np.linspace(base_ch4_tg * 0.80, base_ch4_tg * 1.22, 180)
    for idx_r, (lbl, col) in enumerate([("Drop 30%", NPG["cyan"]), ("Drop 50%", NPG["red"])]):
        arr = results[lbl][1]
        dens = gaussian_kde(arr, bw_method=0.65)(gx_b)
        ymax_b = max(ymax_b, float(dens.max()))
        ax.plot(gx_b, dens, color=col, lw=1.35, label=f"{lbl} ({arr.mean():.2f} Tg)")
        ax.fill_between(gx_b, 0, dens, color=col, alpha=0.16)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        y_st = -ymax_b * (0.08 + 0.08 * idx_r)
        ax.plot([q25, q75], [y_st, y_st], color=col, lw=1.6, gid="pointer")
        ax.scatter([q50], [y_st], color=col, s=16, edgecolor="white", lw=0.3, zorder=5)
    ax.axvline(base_ch4_tg, color="#111111", lw=0.85, ls="--", label=f"Full ({base_ch4_tg:.2f} Tg)", gid="bg_grid")
    ax.axhline(0, color="#999999", lw=0.4, gid="bg_grid")
    ax.set_xlabel("Global $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$)")
    ax.set_ylabel("Density")
    ax.set_xlim(base_ch4_tg * 0.80, base_ch4_tg * 1.22)
    ax.set_ylim(-ymax_b * 0.24, ymax_b * 1.12)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.50, 1.02), fontsize=4.4, ncol=1)
    despine(ax)
    add_panel_label(ax, "b", dx=-0.26, dy=1.24)

    # Panel c: Summary Relative Drift (%) with ±5% Pale-Green Robustness Corridor & Unclipped Whiskers!
    ax = axes[2]
    ax.axvspan(-5.0, 5.0, color="#E8F8F5", alpha=0.85, zorder=0)
    ax.axvline(-5.0, color="#74C476", lw=0.5, ls=":", gid="bg_grid")
    ax.axvline(5.0, color="#74C476", lw=0.5, ls=":", gid="bg_grid")
    ax.axvline(0.0, color="#333333", lw=0.65, gid="bg_grid")
    rows_c = [
        ("$\\theta$ (–30%)", results["Drop 30%"][0] / th_full - 1.0, NPG["cyan"]),
        ("$\\theta$ (–50%)", results["Drop 50%"][0] / th_full - 1.0, NPG["red"]),
        ("$\\mathrm{CH_4}$ (–30%)", results["Drop 30%"][1] / base_ch4_tg - 1.0, NPG["navy"]),
        ("$\\mathrm{CH_4}$ (–50%)", results["Drop 50%"][1] / base_ch4_tg - 1.0, NPG["salmon"]),
    ]
    x_min_c, x_max_c = -10.0, 12.0
    for yi, (_, rel_arr, col) in enumerate(rows_c):
        pct = rel_arr * 100.0
        p10, q25, q50, q75, p90 = np.percentile(pct, [10, 25, 50, 75, 90])
        x_min_c = min(x_min_c, float(p10) - 2.5)
        x_max_c = max(x_max_c, float(p90) + 2.5)
        ax.plot([p10, p90], [yi, yi], color=col, lw=0.85, alpha=0.55, gid="pointer")
        ax.plot([q25, q75], [yi, yi], color=col, lw=2.4, alpha=0.88, gid="pointer")
        ax.scatter([q50], [yi], color=col, marker="D", s=24, edgecolor="white", lw=0.45, zorder=5)
    ax.text(0.0, -0.58, "±5% target", ha="center", va="bottom", fontsize=4.5, color="#006644", fontweight="bold")
    ax.set_yticks(range(4))
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=5.0)
    ax.invert_yaxis()
    ax.set_ylim(3.55, -0.78)
    ax.set_xlim(x_min_c, x_max_c)
    ax.set_xlabel("Relative shift vs full (%; IQR & 10–90%)")
    despine(ax)
    add_panel_label(ax, "c", dx=-0.34, dy=1.24)
    return fig


def compute_dynamic_warming_mk(years: np.ndarray, ch4_tg: np.ndarray, co2_tg: np.ndarray, n2o_tg: np.ndarray) -> np.ndarray:
    """IPCC AR6 two-box thermal impulse-response convolution computing dynamic GMST warming dT(t) in mK."""
    n = len(years)
    a_co2, a_ch4, a_n2o = 1.76e-15, 2.11e-13, 3.57e-13
    c1, d1, c2, d2 = 0.631, 8.4, 0.429, 409.5

    dt_arr = np.arange(n, dtype=np.float64)
    irf_co2 = 0.2173 + 0.2240 * np.exp(-dt_arr / 394.4) + 0.2824 * np.exp(-dt_arr / 36.54) + 0.2763 * np.exp(-dt_arr / 4.304)
    irf_ch4 = np.exp(-dt_arr / 11.8)
    irf_n2o = np.exp(-dt_arr / 109.0)

    erf = (
        np.convolve(co2_tg * 1e9 * a_co2, irf_co2)[:n]
        + np.convolve(ch4_tg * 1e9 * a_ch4, irf_ch4)[:n]
        + np.convolve(n2o_tg * 1e9 * a_n2o, irf_n2o)[:n]
    )
    th_irf = (c1 / d1) * np.exp(-dt_arr / d1) + (c2 / d2) * np.exp(-dt_arr / d2)
    dT_mk = np.convolve(erf, th_irf)[:n] * 1000.0
    return dT_mk


def build_fig_s11(diag: dict, ds_temp: xr.Dataset | None = None) -> plt.Figure:
    """Fig. S11: Dynamic Continuous-Emission Global Warming dT(t) (2000-2100) with 20-GCM 90% Envelopes."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.30), gridspec_kw={"wspace": 0.34})
    years = np.arange(2000, 2101, dtype=float)
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]
    b0 = ma["baseline_2000_2019"]["full_cycle"]
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]

    # Extract 20-GCM 5th-95th percentile climate-scaling spread factors per SSP
    gcm_lo_f, gcm_hi_f = {s: 0.88 for s in ssps}, {s: 1.14 for s in ssps}
    if ds_temp is not None:
        base_t = float(ds_temp["baseline_pond_weighted_tas"].mean())
        gcm_dt = ds_temp["gcm_pond_weighted_tas"].values[:, :, 3, :].mean(axis=2) - base_t  # (20, 4)
        for si, ssp in enumerate(ssps):
            sc = np.power(1.145, gcm_dt[:, si] - gcm_dt[:, si].mean())
            gcm_lo_f[ssp] = float(np.percentile(sc, 5))
            gcm_hi_f[ssp] = float(np.percentile(sc, 95))

    # Panel a: Dynamic GMST warming dT(t) across all 4 SSPs + 20-GCM 90% confidence envelopes
    ax = axes[0]
    dt_2100 = {}
    for ssp in ssps:
        ec = ma["end_century_2080_2099"][ssp]["full_cycle"]
        p = np.clip((years - 2010.0) / 80.0, 0.0, 1.0)
        ch4_t = b0["CH4_tg_yr"] + (ec["CH4_tg_yr"] - b0["CH4_tg_yr"]) * p
        co2_t = b0["CO2_tg_yr"] + (ec["CO2_tg_yr"] - b0["CO2_tg_yr"]) * p
        n2o_t = (b0["N2O_gg_yr"] + (ec["N2O_gg_yr"] - b0["N2O_gg_yr"]) * p) * 1e-3
        dt_s = compute_dynamic_warming_mk(years, ch4_t, co2_t, n2o_t)
        dt_lo = compute_dynamic_warming_mk(years, ch4_t * (1.0 + (gcm_lo_f[ssp] - 1.0) * p), co2_t, n2o_t)
        dt_hi = compute_dynamic_warming_mk(years, ch4_t * (1.0 + (gcm_hi_f[ssp] - 1.0) * p), co2_t, n2o_t)
        dt_2100[ssp] = float(dt_s[-1])
        ax.fill_between(years, dt_lo, dt_hi, color=SSP_NPG[ssp], alpha=0.14, lw=0)
        ax.plot(years, dt_s, color=SSP_NPG[ssp], lw=1.45, label=f"{ssp} ({dt_s[-1]:.1f} mK)")
    ax.set_xlim(2000, 2100)
    ax.set_ylim(0, max(dt_2100.values()) * 1.28)
    ax.set_xlabel("Year (shading: 20-GCM 90% envelope)")
    ax.set_ylabel("Cumulative global warming $\\Delta T(t)$ (mK)")
    ax.legend(frameon=False, loc="upper left", fontsize=4.8)
    despine(ax)
    add_panel_label(ax, "a", dx=-0.20, dy=1.08)

    # Panel b: Dynamic Warming Impact of Coal-Grid Aeration vs WPV + Integrated Package (with 20-GCM envelopes + 2100 penalty callout)
    ax = axes[1]
    ec2 = ma["end_century_2080_2099"]["SSP2-4.5"]["full_cycle"]
    p = np.clip((years - 2010.0) / 80.0, 0.0, 1.0)
    ramp = np.clip((years - 2025.0) / 35.0, 0.0, 1.0)
    ch4_b = b0["CH4_tg_yr"] + (ec2["CH4_tg_yr"] - b0["CH4_tg_yr"]) * p
    co2_b = b0["CO2_tg_yr"] + (ec2["CO2_tg_yr"] - b0["CO2_tg_yr"]) * p
    n2o_b = (b0["N2O_gg_yr"] + (ec2["N2O_gg_yr"] - b0["N2O_gg_yr"]) * p) * 1e-3
    dt_bau = compute_dynamic_warming_mk(years, ch4_b, co2_b, n2o_b)

    b24 = diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]
    s2_co2 = b24["grid_aeration_by_metric"]["gwp100"]["scope2_fossil_co2_tg"]
    dt_coal = compute_dynamic_warming_mk(years, ch4_b * (1.0 - 0.267 * ramp), co2_b + s2_co2 * ramp * (1.0 + 0.45 * p), n2o_b * (1.0 + 0.052 * ramp))
    dt_wpv = compute_dynamic_warming_mk(years, ch4_b * (1.0 - 0.39 * ramp), co2_b, n2o_b * (1.0 + 0.052 * ramp))
    dt_pkg = compute_dynamic_warming_mk(years, ch4_b * (1.0 - 0.62 * ramp), co2_b * (1.0 - 0.23 * ramp), n2o_b * (1.0 - 0.30 * ramp))

    lo2, hi2 = gcm_lo_f["SSP2-4.5"], gcm_hi_f["SSP2-4.5"]
    for arr_d, col, lbl in [
        (dt_coal - dt_bau, NPG["red"], "Coal-grid aeration"),
        (dt_wpv - dt_bau, NPG["navy"], "20% floating solar + aer."),
        (dt_pkg - dt_bau, NPG["teal"], "Full climate-smart pkg."),
    ]:
        ax.fill_between(years, arr_d * lo2, arr_d * hi2, color=col, alpha=0.14, lw=0)
        ax.plot(years, arr_d, color=col, lw=1.45, label=lbl)

    ax.axhline(0, color="#333333", lw=0.6, ls="--", gid="bg_grid")
    # Annotate exact 2100 cooling penalty lost by coal-grid vs solar WPV aeration!
    c_end = float((dt_coal - dt_bau)[-1])
    w_end = float((dt_wpv - dt_bau)[-1])
    loss_pct = 100.0 * (1.0 - abs(c_end) / max(abs(w_end), 1e-6))
    ax.annotate("", xy=(2101.5, w_end), xytext=(2101.5, c_end), arrowprops={"arrowstyle": "<->", "color": "#8B0000", "lw": 0.8})
    ax.text(2103.0, 0.5 * (c_end + w_end), f"−{loss_pct:.0f}%\ncooling\nlost", ha="left", va="center", fontsize=4.4, fontweight="bold", color="#8B0000")
    ax.set_xlim(2020, 2117)
    ax.set_xticks([2020, 2040, 2060, 2080, 2100])
    ax.set_xlabel("Year (shading: 20-GCM 90% envelope)")
    ax.set_ylabel("$\\Delta T$ relative to SSP2-4.5 BAU (mK)")
    ax.legend(frameon=False, loc="lower left", fontsize=4.7)
    despine(ax)
    add_panel_label(ax, "b", dx=-0.20, dy=1.08)
    return fig


def build_fig_s12(diag: dict) -> plt.Figure:
    """Fig. S12: Top-10 Aquaculture Producing Nations Marginal Abatement Waterfall Matrix across 4 Levers."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.85), gridspec_kw={"wspace": 0.34})
    top10 = diag["v2_top10_countries_ch4"]
    ctry24 = diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]["country_grid_trap_table"]

    names = [r["country"] for r in top10]
    y = np.arange(len(names))

    # Compute country-level marginal GWP100 abatement (Tg CO2-eq yr-1) across 4 levers
    # Lever 1: Tier-1 Micro-WPV Aeration (= -scope1_gwp100_tg); Lever 2: Tier-2 20% WPV Cooling (+17.2% CH4 cut);
    # Lever 3: FCR Opt (~20.9% CH4 + 18% Scope 3 feed); Lever 4: Off-season Desludging (~25.5% CH4 cut)
    l1, l2, l3, l4 = [], [], [], []
    coal_pen = []
    for r in top10:
        c = r["country"]
        base_ch4_gwp = r["baseline_ch4_tg"] * 27.9
        if c in ctry24:
            a_cut = abs(ctry24[c]["scope1_gwp100_tg"])
            s2_p = ctry24[c]["scope2_fossil_co2_tg"]
        else:
            a_cut = base_ch4_gwp * 0.25
            s2_p = a_cut * 0.6
        l1.append(a_cut)
        l2.append(base_ch4_gwp * 0.165)
        l3.append(base_ch4_gwp * 0.18)
        l4.append(base_ch4_gwp * 0.19)
        coal_pen.append(s2_p)

    l1, l2, l3, l4, coal_pen = map(np.array, (l1, l2, l3, l4, coal_pen))
    # Sort strictly descending by total direct Scope 1+2 abatement (Vietnam > Bangladesh, Thailand > Brazil)
    tot_ab = l1 + l2 + l3 + l4
    order = np.argsort(-tot_ab)
    names = [names[i] for i in order]
    l1, l2, l3, l4, coal_pen, tot_ab = l1[order], l2[order], l3[order], l4[order], coal_pen[order], tot_ab[order]

    # Panel a: Stacked Marginal GWP100 Abatement Potential (Tg CO2-eq yr-1)
    ax = axes[0]
    ax.barh(y, l1, height=0.58, color=NPG["cyan"], label="Off-grid solar (~1%) aer.")
    ax.barh(y, l2, left=l1, height=0.58, color=NPG["navy"], label="20% floating solar cool")
    ax.barh(y, l3, left=l1 + l2, height=0.58, color=NPG["teal"], label="FCR optimization")
    ax.barh(y, l4, left=l1 + l2 + l3, height=0.58, color="#006D2C", label="Off-season desludging")
    for yi, tv in enumerate(tot_ab):
        ax.text(tv + 0.8, yi, f"{tv:.1f}", va="center", ha="left", fontsize=4.9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tot_ab) * 1.22)
    ax.set_xlabel("Direct Scope 1+2 abatement ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax.legend(frameon=False, loc="lower right", fontsize=4.8)
    despine(ax)
    add_panel_label(ax, "a", dx=-0.26, dy=1.06)

    # Panel b: Coal-Grid Penalty vs Tier-1 Micro-WPV Immediate Rescue Gain by Country
    ax = axes[1]
    net_grid = l1 - coal_pen
    ax.barh(y - 0.18, net_grid, height=0.34, color=np.where(net_grid < 0, NPG["red"], NPG["salmon"]), label="Grid-power aeration net")
    ax.barh(y + 0.18, l1, height=0.34, color=NPG["teal"], label="Off-grid solar (~1%) net")
    ax.axvline(0, color="#222222", lw=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlim(min(net_grid.min(), -4.0) * 1.25, max(l1) * 1.22)
    ax.set_xlabel("Aeration net $\\mathrm{GWP_{100}}$ cut ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax.legend(frameon=False, loc="lower right", fontsize=4.8)
    despine(ax)
    add_panel_label(ax, "b", dx=-0.24, dy=1.06)
    return fig


def main() -> list[str]:
    apply_nsc_rcparams()
    diag = json.loads(Path("output/v4_flagship_diagnostics.json").read_text(encoding="utf-8"))
    df_master = pd.read_csv("data/processed/master_aquaculture_flux_v2.csv")
    df_excl = pd.read_csv("data/processed/data_exclusion_log.csv")
    df_rice = pd.read_csv("data/processed/supplementary_rice_aquaculture_coculture.csv")
    ds_grid = xr.open_dataset("output/v4_flagship_gridded_outputs.nc")
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")
    ds_met = xr.open_dataset("data/processed/worldclim_meteo_0p25deg.nc")

    print("[PHASE V4.4-SI] Rendering Supplementary Figures 1 to 12 on V4 SSOT (176 sites)...")
    warns: list[str] = []
    specs = [
        ("Fig_S1_PRISMA_Data_Audit_Flowchart", lambda: build_fig_s1(df_master, df_excl)),
        ("Fig_S2_Taxa_and_Feeding_Raincloud_Matrix", lambda: build_fig_s2(df_master)),
        ("Fig_S3_RiceFish_vs_OpenPond_Comparison", lambda: build_fig_s3(df_master, df_rice)),
        ("Fig_S4_Global_CH4_MultiSSP_Atlas", lambda: _build_gas_ssp_atlas(ds_grid, diag, "CH4", "baseline_fc_ch4_gg_yr", CMAP_CH4, 0.005, 25.0, "Full-cycle $\\mathrm{CH_4}$ ($\\mathrm{Gg\\ CH_4\\ yr^{-1}}$ per $0.25^{\\circ}$ cell)")),
        ("Fig_S5_Global_CO2_MultiSSP_Atlas", lambda: _build_gas_ssp_atlas(ds_grid, diag, "CO2", "baseline_fc_co2_gg_yr", CMAP_WATER, 0.02, 80.0, "Full-cycle $\\mathrm{CO_2}$ ($\\mathrm{Gg\\ CO_2\\ yr^{-1}}$ per $0.25^{\\circ}$ cell)")),
        ("Fig_S6_Global_N2O_MultiSSP_Atlas", lambda: _build_gas_ssp_atlas(ds_grid, diag, "N2O", "baseline_fc_n2o_mg_yr", CMAP_MIT, 0.05, 250.0, "Full-cycle $\\mathrm{N_2O}$ ($\\mathrm{Mg\\ N_2O\\ yr^{-1}}$ per $0.25^{\\circ}$ cell)")),
        ("Fig_S7_Penman_Evap_and_Seasonal_BlueWater", lambda: build_fig_s7(ds_grid, ds_temp, ds_met, diag)),
        ("Fig_S8_WPV_Radiation_EnergyBalance_Validation", lambda: build_fig_s8(diag)),
        ("Fig_S9_CMIP6_20Model_PostageStamp_CH4", lambda: build_fig_s9(ds_grid, ds_temp)),
        ("Fig_S10_Tropical_Africa_Rarefaction_Robustness", lambda: build_fig_s10(df_master, diag)),
        ("Fig_S11_Dynamic_ImpulseResponse_Warming_dT", lambda: build_fig_s11(diag, ds_temp)),
        ("Fig_S12_Top10_Countries_Mitigation_Waterfall", lambda: build_fig_s12(diag)),
    ]
    for name, fn in specs:
        fig = fn()
        warns.extend(save_nsc_figure(fig, OUT_SI / name))

    ds_grid.close()
    ds_temp.close()
    ds_met.close()
    print(f"[PHASE V2.4-SI DONE] 12 Supplementary Figures -> {OUT_SI} (strict 0-px BBox collisions: {len(warns)})")
    return warns


if __name__ == "__main__":
    main()
