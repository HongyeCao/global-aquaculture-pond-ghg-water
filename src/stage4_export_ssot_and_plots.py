"""Stage 4: Export SSOT LaTeX macros, multi-tab Source_Data.xlsx, and Nature Water
vector Main Figures 1-5 + Extended Data Figures 1-4 (PDF + 300 DPI PNG previews).
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
from matplotlib.colors import LogNorm, PowerNorm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import yaml

warnings.filterwarnings("ignore", category=UserWarning)

# Nature Portfolio vector graphics styling
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "figure.dpi": 300,
    }
)

# Okabe-Ito colorblind-safe palette
SSP_COLORS = {
    "Baseline": "#222222",
    "SSP1-2.6": "#009E73",
    "SSP2-4.5": "#0072B2",
    "SSP3-7.0": "#E69F00",
    "SSP5-8.5": "#D55E00",
}
SAL_COLORS = {
    "freshwater": "#0072B2",
    "marine_brackish": "#009E73",
}
GAS_COLORS = {
    "CH4": "#D55E00",
    "CO2": "#0072B2",
    "N2O": "#CC79A7",
}


def save_dual(fig: plt.Figure, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf.with_suffix(".png"), format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  [FIG] Saved {out_pdf.name} (+ .png)")


def panel_label(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
    )


def write_latex_macros(m: dict, out_tex: Path) -> None:
    """Export complete Single-Source-of-Truth LaTeX macros (zero TBD placeholders)."""
    lcap = m["lcap_diagnostics"]
    cmip = m["cmip6_diagnostics"]
    bj = m["bastviken_alignment"]
    cal = m["calibration"]
    mv = cal["multivariable_ch4_model"]
    bt = m["baseline_totals"]
    ec = m["end_century_decomposition"]
    mit = m["mitigation"]
    mc = m["monte_carlo"]
    scv = m["spatial_cv"]
    sens = m["sensitivity"]
    cont = m["baseline_by_continent"]
    zones = m["baseline_by_zone"]

    # Helper formatters
    def f1(x: float) -> str:
        return f"{float(x):.1f}"

    def f2(x: float) -> str:
        return f"{float(x):.2f}"

    def f0(x: float) -> str:
        return f"{int(round(float(x))):,}"

    def f0plain(x: float) -> str:
        return f"{int(round(float(x)))}"

    ch4_share_gwp100 = 100.0 * (bt["CH4_tg_yr"] * 27.9) / bt["CO2eq100_tg_yr"]
    co2_share_gwp100 = 100.0 * bt["CO2_tg_yr"] / bt["CO2eq100_tg_yr"]
    n2o_share_gwp100 = 100.0 * (bt["N2O_tg_yr"] * 273.0) / bt["CO2eq100_tg_yr"]
    ch4_share_gwp20 = 100.0 * (bt["CH4_tg_yr"] * 81.2) / bt["CO2eq20_tg_yr"]
    fresh_ch4_share = 100.0 * bt["CH4_fresh_tg_yr"] / bt["CH4_tg_yr"]
    marine_ch4_share = 100.0 * bt["CH4_marine_tg_yr"] / bt["CH4_tg_yr"]
    trop_ch4_share = 100.0 * zones["tropical_subtropical"]["CH4_tg_yr"] / bt["CH4_tg_yr"]
    temp_ch4_share = 100.0 * zones["temperate"]["CH4_tg_yr"] / bt["CH4_tg_yr"]

    macros = {
        # Sample & spatial metadata
        "AuditedSampleCount": f0plain(m["n_audited_records"]),
        "AuditedUniqueSites": f0plain(m["n_audited_unique_sites"]),
        "AuditedCHFourCount": f0plain(m["n_audited_ch4"]),
        "AuditedCOTwoCount": f0plain(m["n_audited_co2"]),
        "AuditedNTwoOCount": f0plain(m["n_audited_n2o"]),
        "ExcludedRecordCount": f0plain(m["n_excluded_records"]),
        "LCAPTotalAreaKmSq": f0(lcap["gridded_lcap_total_km2"]),
        "LCAPFreshAreaKmSq": f0(lcap["gridded_freshwater_km2"]),
        "LCAPMarineAreaKmSq": f0(lcap["gridded_marine_brackish_km2"]),
        "LCAPFreshSharePct": f1(lcap["freshwater_share_pct"]),
        "LCAPMarineSharePct": f1(lcap["marine_brackish_share_pct"]),
        "LCAPPolygonCount": f0(lcap["n_lcap_polygons_total"]),
        "LCAPActiveCells": f0(lcap["n_active_0p25deg_pond_cells"]),
        "LCAPAsiaAreaKmSq": f0(lcap["by_continent_km2"]["Asia"]["total_km2"]),
        "LCAPAsiaAreaPct": f1(100.0 * lcap["by_continent_km2"]["Asia"]["total_km2"] / lcap["gridded_lcap_total_km2"]),
        "LCAPTropicalAreaPct": f1(lcap["by_ecoclimatic_zone_km2"]["tropical_subtropical"]["share_of_global_pct"]),
        "LCAPTemperateAreaPct": f1(lcap["by_ecoclimatic_zone_km2"]["temperate"]["share_of_global_pct"]),
        "OverlapDeductedKmSq": f0(lcap["overlap_deducted_km2"]),
        "OverlapPctOfLCAP": f1(lcap["overlap_pct_of_lcap"]),
        "OverlapDeductedCHFourTg": f2(bj["overlap_deducted_natural_ch4_tg_yr"]),
        "SalinityDistHalfKm": f1(lcap["salinity_distance_model"]["d50_km"]),
        "SalinityCVAccPct": f1(lcap["salinity_distance_model"]["cv5_accuracy"] * 100.0),
        # Calibration & biogeochemical drivers
        "EmpiricalThetaGlobal": f2(mv["empirical_theta_global"]),
        "PosteriorThetaTemperate": f2(cal["theta_by_gas_zone"]["CH4"]["temperate"]["mean"]),
        "PosteriorThetaTropical": f2(cal["theta_by_gas_zone"]["CH4"]["tropical_subtropical"]["mean"]),
        "PosteriorThetaBoreal": f2(cal["theta_by_gas_zone"]["CH4"]["boreal_arctic"]["mean"]),
        "MarineCHFourRedPct": f1(mv["marine_vs_freshwater_reduction_pct"]),
        "AerationCHFourMult": f2(mv["aerated_vs_unaerated_multiplier"]),
        "AerationCHFourRedPct": f1(mv["aerated_vs_unaerated_reduction_pct"]),
        # Climate warming
        "CMIPModelCount": f0plain(cmip["n_cmip6_models"]),
        "WarmingSSPOneC": f2(cmip["warming_summary_pond_weighted_c"]["SSP1-2.6"]["end_century"]["pond_weighted_dt_mean_c"]),
        "WarmingSSPTwoC": f2(cmip["warming_summary_pond_weighted_c"]["SSP2-4.5"]["end_century"]["pond_weighted_dt_mean_c"]),
        "WarmingSSPThreeC": f2(cmip["warming_summary_pond_weighted_c"]["SSP3-7.0"]["end_century"]["pond_weighted_dt_mean_c"]),
        "WarmingSSPFiveC": f2(cmip["warming_summary_pond_weighted_c"]["SSP5-8.5"]["end_century"]["pond_weighted_dt_mean_c"]),
        "WarmingSSPFiveSDC": f2(cmip["warming_summary_pond_weighted_c"]["SSP5-8.5"]["end_century"]["pond_weighted_dt_sd_c"]),
        # Contemporary baseline (2000-2019)
        "AquaBaseCHFourTg": f2(bt["CH4_tg_yr"]),
        "AquaBaseCHFourCILow": f2(mc["baseline"]["CH4_tg_yr"]["ci95_low"]),
        "AquaBaseCHFourCIHigh": f2(mc["baseline"]["CH4_tg_yr"]["ci95_high"]),
        "AquaBaseFreshCHFourTg": f2(bt["CH4_fresh_tg_yr"]),
        "AquaBaseMarineCHFourTg": f2(bt["CH4_marine_tg_yr"]),
        "AquaBaseFreshCHFourPct": f1(fresh_ch4_share),
        "AquaBaseMarineCHFourPct": f1(marine_ch4_share),
        "AquaBaseCOTwoTg": f2(bt["CO2_tg_yr"]),
        "AquaBaseCOTwoCILow": f2(mc["baseline"]["CO2_tg_yr"]["ci95_low"]),
        "AquaBaseCOTwoCIHigh": f2(mc["baseline"]["CO2_tg_yr"]["ci95_high"]),
        "AquaBaseNTwoOGg": f1(bt["N2O_gg_yr"]),
        "AquaBaseNTwoOCILow": f1(mc["baseline"]["N2O_gg_yr"]["ci95_low"]),
        "AquaBaseNTwoOCIHigh": f1(mc["baseline"]["N2O_gg_yr"]["ci95_high"]),
        "AquaBaseCOEqHundredTg": f1(bt["CO2eq100_tg_yr"]),
        "AquaBaseCOEqHundredCILow": f1(mc["baseline"]["CO2eq100_tg_yr"]["ci95_low"]),
        "AquaBaseCOEqHundredCIHigh": f1(mc["baseline"]["CO2eq100_tg_yr"]["ci95_high"]),
        "AquaBaseCOEqTwentyTg": f1(bt["CO2eq20_tg_yr"]),
        "AquaBaseCOEqTwentyCILow": f1(mc["baseline"]["CO2eq20_tg_yr"]["ci95_low"]),
        "AquaBaseCOEqTwentyCIHigh": f1(mc["baseline"]["CO2eq20_tg_yr"]["ci95_high"]),
        "BaseCHFourShareGWP百": f1(ch4_share_gwp100),  # kept ASCII alias below
        "BaseCHFourShareGWPHundred": f1(ch4_share_gwp100),
        "BaseCOTwoShareGWPHundred": f1(co2_share_gwp100),
        "BaseNTwoOShareGWPHundred": f1(n2o_share_gwp100),
        "BaseCHFourShareGWPTwenty": f1(ch4_share_gwp20),
        "AsiaBaseCHFourTg": f2(cont["Asia"]["CH4_tg_yr"]),
        "AsiaBaseCHFourPct": f1(cont["Asia"]["CH4_share_pct"]),
        "AsiaBaseCOEqHundredTg": f1(cont["Asia"]["CO2eq100_tg_yr"]),
        "TropicalBaseCHFourPct": f1(trop_ch4_share),
        "TemperateBaseCHFourPct": f1(temp_ch4_share),
        "AquaArealIntensity": f1(m["aqua_areal_intensity_g_ch4_m2_yr"]),
        "NaturalLakeArealIntensity": f1(m["natural_lake_areal_intensity_g_ch4_m2_yr"]),
        "AquaToNaturalIntensityRatio": f1(m["aqua_to_natural_intensity_ratio"]),
        # End-of-century SSP projections (2080-2099)
        "AquaSSPOneCHFourTg": f2(ec["SSP1-2.6"]["coupled"]["CH4_tg_yr"]),
        "AquaSSPTwoCHFourTg": f2(ec["SSP2-4.5"]["coupled"]["CH4_tg_yr"]),
        "AquaSSPThreeCHFourTg": f2(ec["SSP3-7.0"]["coupled"]["CH4_tg_yr"]),
        "AquaSSPFiveCHFourTg": f2(ec["SSP5-8.5"]["coupled"]["CH4_tg_yr"]),
        "AquaSSPFiveCHFourCILow": f2(mc["end_century_by_ssp"]["SSP5-8.5"]["CH4_tg_yr"]["ci95_low"]),
        "AquaSSPFiveCHFourCIHigh": f2(mc["end_century_by_ssp"]["SSP5-8.5"]["CH4_tg_yr"]["ci95_high"]),
        "AquaSSPOneCOEqHundredTg": f1(ec["SSP1-2.6"]["coupled"]["CO2eq100_tg_yr"]),
        "AquaSSPTwoCOEqHundredTg": f1(ec["SSP2-4.5"]["coupled"]["CO2eq100_tg_yr"]),
        "AquaSSPThreeCOEqHundredTg": f1(ec["SSP3-7.0"]["coupled"]["CO2eq100_tg_yr"]),
        "AquaSSPFiveCOEqHundredTg": f1(ec["SSP5-8.5"]["coupled"]["CO2eq100_tg_yr"]),
        "AquaSSPFiveCOEqTwentyTg": f1(ec["SSP5-8.5"]["coupled"]["CO2eq20_tg_yr"]),
        "AquaSSPTwoPctInc": f1(ec["SSP2-4.5"]["pct_increase_ch4_total"]),
        "AquaSSPFivePctInc": f1(ec["SSP5-8.5"]["pct_increase_ch4_total"]),
        "AquaPctIncreaseRange": str(m["pct_increase_range"]),
        "AquaWarmOnlyPctRange": str(m["warming_only_pct_increase_range"]),
        "SSPFiveClimSharePct": f1(ec["SSP5-8.5"]["climate_share_of_ch4_increase_pct"]),
        "SSPFiveExpSharePct": f1(ec["SSP5-8.5"]["expansion_share_of_ch4_increase_pct"]),
        "SSPFiveInterSharePct": f1(ec["SSP5-8.5"]["interaction_share_of_ch4_increase_pct"]),
        "SSPTwoClimSharePct": f1(ec["SSP2-4.5"]["climate_share_of_ch4_increase_pct"]),
        "SSPTwoExpSharePct": f1(ec["SSP2-4.5"]["expansion_share_of_ch4_increase_pct"]),
        "SSPTwoInterSharePct": f1(ec["SSP2-4.5"]["interaction_share_of_ch4_increase_pct"]),
        # Mitigation levers
        "MitigationPotentialPct": f1(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["ch4_reduction_pct"]),
        "MitigationCOEqRedPctSSPTwo": f1(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["co2eq100_reduction_pct"]),
        "MitigationOffsetTotalSSPTwoPct": f1(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["offset_of_total_ch4_increase_pct"]),
        "MitigationOffsetTotalSSPFivePct": f1(mit["by_ssp"]["SSP5-8.5"]["combined_package"]["offset_of_total_ch4_increase_pct"]),
        "MitigationAvoidedCHFourSSPTwoTg": f2(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["avoided_ch4_tg_yr"]),
        "MitigationAvoidedCHFourSSPFiveTg": f2(mit["by_ssp"]["SSP5-8.5"]["combined_package"]["avoided_ch4_tg_yr"]),
        "MitigationAvoidedCOEqSSPTwoTg": f1(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["avoided_co2eq100_tg_yr"]),
        "MitigationAvoidedCOEqSSPFiveTg": f1(mit["by_ssp"]["SSP5-8.5"]["combined_package"]["avoided_co2eq100_tg_yr"]),
        "MitigationNetCHFourSSPTwoTg": f2(mit["by_ssp"]["SSP2-4.5"]["combined_package"]["mitigated_ch4_tg_yr"]),
        "MitigationAerRedPct": f1(mit["lever_fleet_reduction_fractions"]["mechanical_aeration"]["CH4"] * 100.0),
        "MitigationFCRRedPct": f1(mit["lever_fleet_reduction_fractions"]["fcr_optimization"]["CH4"] * 100.0),
        "MitigationSedRedPct": f1(mit["lever_fleet_reduction_fractions"]["sediment_removal"]["CH4"] * 100.0),
        # Uncertainty, CV & Sensitivity
        "ClassicalUnstratCV": f1(mc["classical_unstratified_ch4_cv_pct"]),
        "ConvergedRegionalCV": f1(mc["converged_regional_cv_pct"]),
        "MCDrawsFormatted": f0(mc["n_draws"]),
        "VarDecompFluxPct": f1(mc["variance_decomposition_ssp585_ch4_pct"]["flux_ef"]),
        "VarDecompCMIPPct": f1(mc["variance_decomposition_ssp585_ch4_pct"]["cmip6_models"]),
        "VarDecompLCAPPct": f1(mc["variance_decomposition_ssp585_ch4_pct"]["lcap_mapping"]),
        "VarDecompExpPct": f1(mc["variance_decomposition_ssp585_ch4_pct"]["ssp_expansion"]),
        "VarDecompThetaPct": f1(mc["variance_decomposition_ssp585_ch4_pct"]["theta_sensitivity"]),
        "SpatialCVCHFourRho": f2(scv["CH4"]["spatial_block_cv"]["spearman_rho"]),
        "SpatialCVCHFourLogRMSE": f2(scv["CH4"]["spatial_block_cv"]["log10_rmse"]),
        "SpatialCVCOTwoRho": f2(scv["CO2"]["spatial_block_cv"]["spearman_rho"]),
        "SpatialCVNTwoORho": f2(scv["N2O"]["spatial_block_cv"]["spearman_rho"]),
        "SensWinsorizedCHFourTg": f2(sens["winsorized_p95_outliers"]["baseline_ch4_tg_yr"]),
        "SensCoastalFifteenDiffPct": f1(abs(sens["coastal_15km_threshold"]["diff_vs_primary_pct"])),
        "SensRawArithDiffPct": f2(sens["unregularized_stratum_arithmetic"]["diff_vs_primary_pct"]),
        "SensBackfillCHFourTg": f2(sens["cruts_temp_backfill"]["baseline_ch4_tg_yr"]),
        "SensBackfillMatR": f2(cmip["master_temp_validation"]["reported_mat_r"]),
        "SensBackfillProxySites": f0plain(cmip["master_temp_validation"]["pending_proxy_n_unique_sites"]),
        "SensBackfillProxyBiasC": f2(cmip["master_temp_validation"]["pending_proxy_mean_bias_c"]),
    }
    # Remove any non-ASCII macro key
    macros.pop("BaseCHFourShareGWP百", None)

    lines = ["% AUTO-GENERATED BY src/stage4_export_ssot_and_plots.py — DO NOT EDIT BY HAND"]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SSOT] Exported {len(macros)} LaTeX macros -> {out_tex}")


def export_source_data_excel(m: dict, df_master: pd.DataFrame, out_xlsx: Path) -> None:
    """Export comprehensive multi-tab Source_Data.xlsx for Nature Water."""
    # Tab 1: Baseline by continent & top 15 countries
    rows_cont = []
    for cname, vals in m["baseline_by_continent"].items():
        rows_cont.append({"Region_Type": "Continent", "Region": cname, **vals})
    for zname, vals in m["baseline_by_zone"].items():
        rows_cont.append({"Region_Type": "Ecoclimatic_Zone", "Region": zname, **vals})
    df_fig1 = pd.DataFrame(rows_cont)

    # Tab 2: Empirical flux summary by gas x salinity x zone
    rows_emp = []
    for gas, sdict in m["calibration"]["e20_table"].items():
        for sal, zdict in sdict.items():
            for zn, vals in zdict.items():
                rows_emp.append({"gas_species": gas, "water_salinity_class": sal, "ecoclimatic_zone": zn, **vals})
    df_fig2 = pd.DataFrame(rows_emp)

    # Tab 3: SSP Trajectories
    df_fig3_traj = pd.DataFrame(m["trajectory_table"])

    # Tab 4: End-of-Century Driver Decomposition
    rows_dec = []
    for ssp, d in m["end_century_decomposition"].items():
        rows_dec.append(
            {
                "scenario": ssp,
                "baseline_ch4_tg_yr": m["baseline_totals"]["CH4_tg_yr"],
                "coupled_ch4_tg_yr": d["coupled"]["CH4_tg_yr"],
                "warming_only_ch4_tg_yr": d["warming_only"]["CH4_tg_yr"],
                "expansion_only_ch4_tg_yr": d["expansion_only"]["CH4_tg_yr"],
                "delta_ch4_climate_tg_yr": d["delta_ch4_climate_tg_yr"],
                "delta_ch4_expansion_tg_yr": d["delta_ch4_expansion_tg_yr"],
                "delta_ch4_interaction_tg_yr": d["delta_ch4_interaction_tg_yr"],
                "pct_increase_ch4_total": d["pct_increase_ch4_total"],
                "pct_increase_ch4_warming_only": d["pct_increase_ch4_warming_only"],
                "coupled_co2eq100_tg_yr": d["coupled"]["CO2eq100_tg_yr"],
                "coupled_co2eq20_tg_yr": d["coupled"]["CO2eq20_tg_yr"],
            }
        )
    df_fig3_dec = pd.DataFrame(rows_dec)

    # Tab 5: Mitigation levers across SSPs
    rows_mit = []
    for ssp, ldict in m["mitigation"]["by_ssp"].items():
        for lname, vals in ldict.items():
            rows_mit.append({"scenario": ssp, "mitigation_lever": lname, **vals})
    df_fig4 = pd.DataFrame(rows_mit)

    # Tab 6: Monte Carlo Uncertainty & Spatial Block CV
    rows_mc = []
    for gkey, stats in m["monte_carlo"]["baseline"].items():
        rows_mc.append({"period": "Baseline_2000_2019", "scenario": "Baseline", "metric": gkey, **stats})
    for ssp, mdict in m["monte_carlo"]["end_century_by_ssp"].items():
        for gkey, stats in mdict.items():
            rows_mc.append({"period": "EndCentury_2080_2099", "scenario": ssp, "metric": gkey, **stats})
    df_fig5_mc = pd.DataFrame(rows_mc)

    rows_var = []
    for ssp_k, vdict in [
        ("SSP2-4.5", m["monte_carlo"]["variance_decomposition_ssp245_ch4_pct"]),
        ("SSP5-8.5", m["monte_carlo"]["variance_decomposition_ssp585_ch4_pct"]),
    ]:
        for comp, pct in vdict.items():
            rows_var.append({"scenario": ssp_k, "uncertainty_source": comp, "variance_share_pct": pct})
    df_fig5_var = pd.DataFrame(rows_var)

    # Tab 7: Spatial CV & Sensitivity Suite
    rows_sens = []
    for sname, sdict in m["sensitivity"].items():
        rows_sens.append({"sensitivity_case": sname, **sdict})
    df_ed_sens = pd.DataFrame(rows_sens)

    rows_cv = []
    for gas, cdict in m["spatial_cv"].items():
        rows_cv.append({"gas": gas, "cv_scheme": "Spatial_Block_5deg", **cdict["spatial_block_cv"]})
        rows_cv.append({"gas": gas, "cv_scheme": "Leave_One_Country_Out", **cdict["leave_one_country_out_cv"]})
    df_ed_cv = pd.DataFrame(rows_cv)

    sheets = {
        "Fig1_Baseline_Regions": df_fig1,
        "Fig2_Empirical_Strata": df_fig2,
        "Fig3_SSP_Trajectories": df_fig3_traj,
        "Fig3_Driver_Decomp": df_fig3_dec,
        "Fig4_Mitigation": df_fig4,
        "Fig5_MC_Uncertainty": df_fig5_mc,
        "Fig5_Variance_Decomp": df_fig5_var,
        "ED_Spatial_CV": df_ed_cv,
        "ED_Sensitivity_Suite": df_ed_sens,
    }
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, df_s in sheets.items():
            df_s.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    print(f"[SOURCE DATA] Wrote {len(sheets)} worksheets -> {out_xlsx}")


def plot_fig1_global_baseline(ds_grid: xr.Dataset, m: dict, out_pdf: Path) -> None:
    """Fig. 1: Global baseline aquaculture pond CH4 map, latitudinal profile, and multi-gas forcing."""
    fig = plt.figure(figsize=(7.2, 4.45))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.35, 1.0], width_ratios=[1.22, 1.0], hspace=0.34, wspace=0.46)

    # (a) Global Robinson map spanning top row
    ax_map = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax_map.add_feature(cfeature.LAND, facecolor="#EFEFEF", edgecolor="none", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#555555", zorder=2)
    ax_map.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#AAAAAA", zorder=2)

    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    ch4_gg = ds_grid["baseline_ch4_gg_yr"].values
    iy, ix = np.where(ch4_gg > 0)
    vals = ch4_gg[iy, ix]
    order = np.argsort(vals)
    sc = ax_map.scatter(
        lons[ix[order]],
        lats[iy[order]],
        c=vals[order],
        s=np.clip(2.0 + 3.2 * np.log1p(vals[order] * 5.0), 2.5, 22.0),
        cmap="inferno_r",
        norm=LogNorm(vmin=max(np.percentile(vals, 5), 1e-3), vmax=np.percentile(vals, 99.5)),
        transform=ccrs.PlateCarree(),
        alpha=0.88,
        edgecolors="none",
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax_map, orientation="vertical", fraction=0.025, pad=0.025, shrink=0.85)
    cbar.set_label("Baseline $\\mathrm{CH_4}$ ($\\mathrm{Gg\\ CH_4\\ yr^{-1}\\ cell^{-1}}$)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.0)
    ax_map.set_title("Contemporary global aquaculture pond $\\mathrm{CH_4}$ emissions (2000–2019, $0.25^{\\circ}$)", pad=6)
    fig.text(0.06, 0.92, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")

    # (b) Latitudinal zonal profile (5-deg bands)
    ax_lat = fig.add_subplot(gs[1, 0])
    lat_bins = np.arange(-50, 70, 5)
    lat_centers = lat_bins[:-1] + 2.5
    ch4_lat = np.zeros(len(lat_centers))
    area_lat = np.zeros(len(lat_centers))
    area_km2 = ds_grid["pond_area_km2"].values
    for i, (b0, b1) in enumerate(zip(lat_bins[:-1], lat_bins[1:])):
        row_m = (lats >= b0) & (lats < b1)
        ch4_lat[i] = float(np.nansum(ch4_gg[row_m, :]) * 1e-3)  # Tg CH4/yr
        area_lat[i] = float(np.nansum(area_km2[row_m, :]) * 1e-3)  # 10^3 km2

    ax_lat.bar(lat_centers, ch4_lat, width=4.2, color="#D55E00", alpha=0.82, label="$\\mathrm{CH_4}$ emission")
    ax_lat.set_xlabel("Latitude ($^{\\circ}$)")
    ax_lat.set_ylabel("$\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$ per $5^{\\circ}$ band)", color="#D55E00")
    ax_lat.tick_params(axis="y", labelcolor="#D55E00")
    ax_lat.spines["top"].set_visible(False)
    ax_lat.axvline(0, color="#999999", lw=0.5, ls="--")
    ax_lat.set_xlim(-45, 65)

    ax_lat2 = ax_lat.twinx()
    ax_lat2.plot(lat_centers, area_lat, color="#0072B2", lw=1.3, marker="o", ms=2.2, label="Pond area")
    ax_lat2.set_ylabel("Pond area ($10^3\\ \\mathrm{km^2}$)", color="#0072B2")
    ax_lat2.tick_params(axis="y", labelcolor="#0072B2")
    ax_lat2.spines["top"].set_visible(False)
    ax_lat.set_title("Zonal distribution of ponds and $\\mathrm{CH_4}$", pad=4)
    panel_label(ax_lat, "b", x=-0.16, y=1.12)

    # (c) Multi-gas CO2-eq forcing breakdown (GWP100 vs GWP20, freshwater vs marine)
    ax_bar = fig.add_subplot(gs[1, 1])
    bt = m["baseline_totals"]
    cats = ["GWP100\nFreshwater", "GWP100\nMarine", "GWP20\nFreshwater", "GWP20\nMarine"]
    ch4_vals = [
        bt["CH4_fresh_tg_yr"] * 27.9,
        bt["CH4_marine_tg_yr"] * 27.9,
        bt["CH4_fresh_tg_yr"] * 81.2,
        bt["CH4_marine_tg_yr"] * 81.2,
    ]
    co2_vals = [bt["CO2_fresh_tg_yr"], bt["CO2_marine_tg_yr"], bt["CO2_fresh_tg_yr"], bt["CO2_marine_tg_yr"]]
    n2o_vals = [
        bt["N2O_fresh_gg_yr"] * 1e-3 * 273.0,
        bt["N2O_marine_gg_yr"] * 1e-3 * 273.0,
        bt["N2O_fresh_gg_yr"] * 1e-3 * 273.0,
        bt["N2O_marine_gg_yr"] * 1e-3 * 273.0,
    ]
    x = np.arange(len(cats))
    w = 0.56
    ax_bar.bar(x, ch4_vals, width=w, color=GAS_COLORS["CH4"], label="$\\mathrm{CH_4}$")
    ax_bar.bar(x, co2_vals, width=w, bottom=ch4_vals, color=GAS_COLORS["CO2"], label="$\\mathrm{CO_2}$")
    bottom2 = [c + o for c, o in zip(ch4_vals, co2_vals)]
    ax_bar.bar(x, n2o_vals, width=w, bottom=bottom2, color=GAS_COLORS["N2O"], label="$\\mathrm{N_2O}$")
    for xi, tot in zip(x, [b + n for b, n in zip(bottom2, n2o_vals)]):
        ax_bar.text(xi, tot + 5.0, f"{tot:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cats, fontsize=6.0)
    ax_bar.set_ylabel("Radiative forcing ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax_bar.set_ylim(0, max(bottom2) * 1.34)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.9, columnspacing=0.6, fontsize=5.8)
    ax_bar.set_title("Multi-gas forcing by salinity class", pad=4)
    panel_label(ax_bar, "c", x=-0.24, y=1.12)

    save_dual(fig, out_pdf)


def plot_fig2_empirical_controls(df_master: pd.DataFrame, m: dict, out_pdf: Path) -> None:
    """Fig. 2: Empirical biogeochemical controls (salinity, temperature sensitivity, aeration)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.34})
    rng = np.random.default_rng(42)

    # (a) Multi-gas flux distributions stratified by salinity (signed log/symlog display)
    ax = axes[0]
    gases = ["CH4", "CO2", "N2O"]
    positions = [0.8, 1.2, 2.3, 2.7, 3.8, 4.2]
    data_list = []
    colors_box = []
    for g in gases:
        for sal in ["freshwater", "marine_brackish"]:
            sub = df_master[(df_master["gas_species"] == g) & (df_master["water_salinity_class"] == sal)]["flux_mg_m2_d"].to_numpy()
            data_list.append(sub)
            colors_box.append(SAL_COLORS[sal])

    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.1},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
    )
    for patch, col in zip(bp["boxes"], colors_box):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
    for pos, vals, col in zip(positions, data_list, colors_box):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals, color=col, s=8, alpha=0.72, edgecolors="none", zorder=3)

    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(-5000, 18000)
    ax.axhline(0, color="#666666", lw=0.6, ls="--")
    ax.set_xticks([1.0, 2.5, 4.0])
    ax.set_xticklabels(["$\\mathrm{CH_4}$", "$\\mathrm{CO_2}$", "$\\mathrm{N_2O}$"])
    ax.set_ylabel("Observed flux ($\\mathrm{mg\\ m^{-2}\\ d^{-1}}$, symlog)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Custom legend
    handles = [
        mpl.patches.Patch(facecolor=SAL_COLORS["freshwater"], alpha=0.5, edgecolor=SAL_COLORS["freshwater"], label="Freshwater"),
        mpl.patches.Patch(facecolor=SAL_COLORS["marine_brackish"], alpha=0.5, edgecolor=SAL_COLORS["marine_brackish"], label="Marine/brackish"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=5.8)
    ax.set_title("Salinity control ($n=190$ records)", pad=4)
    panel_label(ax, "a", x=-0.20, y=1.12)

    # (b) Temperature sensitivity curves (observed CH4 vs T + calibrated theta response)
    ax = axes[1]
    ch4 = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_mg_m2_d"] > 0)]
    for sal, lbl in [("freshwater", "Freshwater"), ("marine_brackish", "Marine/brackish")]:
        s = ch4[ch4["water_salinity_class"] == sal]
        ax.scatter(
            s["water_temp_c"],
            s["flux_mg_m2_d"],
            color=SAL_COLORS[sal],
            s=14,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.3,
            label=lbl,
        )
    t_grid = np.linspace(9.0, 27.0, 100)
    th_temp = m["calibration"]["theta_by_gas_zone"]["CH4"]["temperate"]["mean"]
    th_trop = m["calibration"]["theta_by_gas_zone"]["CH4"]["tropical_subtropical"]["mean"]
    th_sd = m["calibration"]["theta_by_gas_zone"]["CH4"]["temperate"]["sd"]
    # Plot salinity-anchored median scaling curves for visual clarity
    y_fr = 56.0 * np.power(th_temp, t_grid - 17.0)
    y_fr_lo = 56.0 * np.power(th_temp - 1.96 * th_sd, t_grid - 17.0)
    y_fr_hi = 56.0 * np.power(th_temp + 1.96 * th_sd, t_grid - 17.0)
    ax.plot(t_grid, y_fr, color=SAL_COLORS["freshwater"], lw=1.4)
    ax.fill_between(t_grid, y_fr_lo, y_fr_hi, color=SAL_COLORS["freshwater"], alpha=0.14)

    y_ma = 5.1 * np.power(th_trop, t_grid - 19.0)
    ax.plot(t_grid, y_ma, color=SAL_COLORS["marine_brackish"], lw=1.4, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("Site mean temperature ($^{\\circ}\\mathrm{C}$)")
    ax.set_ylabel("$\\mathrm{CH_4}$ flux ($\\mathrm{mg\\ CH_4\\ m^{-2}\\ d^{-1}}$)")
    ax.text(
        0.04,
        0.95,
        f"$\\theta_{{\\mathrm{{temp}}}}={th_temp:.2f}$\n$\\theta_{{\\mathrm{{trop}}}}={th_trop:.2f}$\nMarine: $-91.7\\%$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Temperature sensitivity ($\\theta$)", pad=4)
    panel_label(ax, "b", x=-0.20, y=1.12)

    # (c) Aeration status contrast for CH4
    ax = axes[2]
    statuses = ["unaerated", "unspecified", "aerated"]
    labels = ["Unaerated\n($n=12$)", "Unspecified\n($n=50$)", "Aerated\n($n=9$)"]
    cols_a = ["#D55E00", "#888888", "#009E73"]
    vals_a = [ch4[ch4["aeration_status"] == st]["flux_mg_m2_d"].to_numpy() for st in statuses]
    bp2 = ax.boxplot(
        vals_a,
        positions=[1, 2, 3],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.1},
    )
    for patch, col in zip(bp2["boxes"], cols_a):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
    for pos, vals, col in zip([1, 2, 3], vals_a, cols_a):
        jit = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jit, vals, color=col, s=11, alpha=0.8, edgecolors="none", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels, fontsize=6.0)
    ax.set_ylabel("$\\mathrm{CH_4}$ flux ($\\mathrm{mg\\ CH_4\\ m^{-2}\\ d^{-1}}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    red_pct = m["calibration"]["multivariable_ch4_model"]["aerated_vs_unaerated_reduction_pct"]
    ax.annotate(
        f"Adjusted: $-{red_pct:.1f}\\%$",
        xy=(3, 18),
        xytext=(1.75, 1400),
        fontsize=6.0,
        fontweight="bold",
        color="#007A57",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#007A57", "lw": 0.8},
    )
    ax.set_title("Mechanical aeration contrast", pad=4)
    panel_label(ax, "c", x=-0.20, y=1.12)

    save_dual(fig, out_pdf)


def plot_fig3_ssp_trajectories(m: dict, out_pdf: Path) -> None:
    """Fig. 3: 2000-2099 SSP trajectories, multi-gas CO2-eq totals, and driver decomposition."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.34})
    df_traj = pd.DataFrame(m["trajectory_table"])
    periods_ord = ["2000-2019", "2020-2039", "2040-2059", "2060-2079", "2080-2099"]
    p_short = ["00–19", "20–39", "40–59", "60–79", "80–99"]
    x_idx = np.arange(len(periods_ord))
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]

    # (a) CH4 trajectories (coupled solid + warming-only dashed + MC CI bands for SSP1 & SSP5)
    ax = axes[0]
    mc_base_lo = m["monte_carlo"]["baseline"]["CH4_tg_yr"]["ci95_low"]
    mc_base_hi = m["monte_carlo"]["baseline"]["CH4_tg_yr"]["ci95_high"]
    for ssp in ssps:
        sub = df_traj[df_traj["scenario"] == ssp].set_index("period").loc[periods_ord]
        y_c = sub["ch4_tg_yr"].to_numpy()
        y_w = sub["ch4_warming_only_tg_yr"].to_numpy()
        col = SSP_COLORS[ssp]
        ax.plot(x_idx, y_c, color=col, lw=1.6, marker="o", ms=2.6, label=ssp)
        ax.plot(x_idx, y_w, color=col, lw=0.95, ls="--", alpha=0.75)
        if ssp in ("SSP1-2.6", "SSP5-8.5"):
            end_lo = m["monte_carlo"]["end_century_by_ssp"][ssp]["CH4_tg_yr"]["ci95_low"]
            end_hi = m["monte_carlo"]["end_century_by_ssp"][ssp]["CH4_tg_yr"]["ci95_high"]
            # Smooth envelope interpolation proportional to trajectory progression
            prog = (y_c - y_c[0]) / max(y_c[-1] - y_c[0], 1e-6)
            lo_env = y_c * ((mc_base_lo / y_c[0]) * (1 - prog) + (end_lo / y_c[-1]) * prog)
            hi_env = y_c * ((mc_base_hi / y_c[0]) * (1 - prog) + (end_hi / y_c[-1]) * prog)
            ax.fill_between(x_idx, lo_env, hi_env, color=col, alpha=0.11, linewidth=0)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(p_short, fontsize=6.0)
    ax.set_xlabel("Time period (2000–2099)")
    ax.set_ylabel("Global pond $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.4)
    ax.text(0.97, 0.04, "Solid: coupled\nDashed: climate only", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color="#444444")
    ax.set_title("Global $\\mathrm{CH_4}$ emission trajectories", pad=4)
    panel_label(ax, "a", x=-0.20, y=1.12)

    # (b) End-of-century total multi-gas CO2-eq (GWP100 vs GWP20)
    ax = axes[1]
    labels_b = ["Base"] + [s.replace("SSP", "") for s in ssps]
    eq100 = [m["baseline_totals"]["CO2eq100_tg_yr"]] + [
        m["end_century_decomposition"][s]["coupled"]["CO2eq100_tg_yr"] for s in ssps
    ]
    eq20 = [m["baseline_totals"]["CO2eq20_tg_yr"]] + [
        m["end_century_decomposition"][s]["coupled"]["CO2eq20_tg_yr"] for s in ssps
    ]
    xb = np.arange(len(labels_b))
    w = 0.36
    ax.bar(xb - w / 2, eq100, width=w, color="#0072B2", label="GWP100")
    ax.bar(xb + w / 2, eq20, width=w, color="#E69F00", label="GWP20")
    for xi, v100, v20 in zip(xb, eq100, eq20):
        ax.text(xi - w / 2, v100 + 12, f"{v100:.0f}", ha="center", va="bottom", fontsize=5.2, color="#005587")
        ax.text(xi + w / 2, v20 + 12, f"{v20:.0f}", ha="center", va="bottom", fontsize=5.2, color="#B37700")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=5.8)
    ax.set_xlabel("Scenario (2080–2099 vs Baseline)")
    ax.set_ylabel("Multi-gas forcing ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax.set_ylim(0, max(eq20) * 1.17)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.8)
    ax.set_title("End-of-century $\\mathrm{CO_2\\text{-}eq}$ forcing", pad=4)
    panel_label(ax, "b", x=-0.20, y=1.12)

    # (c) Exact additive factor decomposition of 2080-2099 CH4 increase
    ax = axes[2]
    d_clim = [m["end_century_decomposition"][s]["delta_ch4_climate_tg_yr"] for s in ssps]
    d_exp = [m["end_century_decomposition"][s]["delta_ch4_expansion_tg_yr"] for s in ssps]
    d_int = [m["end_century_decomposition"][s]["delta_ch4_interaction_tg_yr"] for s in ssps]
    xc = np.arange(len(ssps))
    wc = 0.55
    ax.bar(xc, d_clim, width=wc, color="#D55E00", label="Climate warming")
    ax.bar(xc, d_exp, width=wc, bottom=d_clim, color="#009E73", label="Pond expansion")
    b2 = [c + e for c, e in zip(d_clim, d_exp)]
    ax.bar(xc, d_int, width=wc, bottom=b2, color="#CC79A7", label="Warming $\\times$ expansion")
    for xi, tot, s in zip(xc, [b + i for b, i in zip(b2, d_int)], ssps):
        pct = m["end_century_decomposition"][s]["pct_increase_ch4_total"]
        ax.text(xi, tot + 0.14, f"+{pct:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([s.replace("SSP", "") for s in ssps], fontsize=6.0)
    ax.set_xlabel("SSP scenario (2080–2099)")
    ax.set_ylabel("$\\Delta\\mathrm{CH_4}$ vs 2000–2019 ($\\mathrm{Tg\\ yr^{-1}}$)")
    ax.set_ylim(0, max([b + i for b, i in zip(b2, d_int)]) * 1.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax.set_title("Driver decomposition of $\\Delta\\mathrm{CH_4}$", pad=4)
    panel_label(ax, "c", x=-0.20, y=1.12)

    save_dual(fig, out_pdf)


def plot_fig4_mitigation(m: dict, out_pdf: Path) -> None:
    """Fig. 4: Management mitigation waterfall (SSP2-4.5), cross-SSP abatement, and multi-gas trade-offs."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), gridspec_kw={"wspace": 0.35})

    # (a) SSP2-4.5 CH4 Waterfall chart (Baseline -> +Warm -> +Exp+Int -> -Aer -> -FCR -> -Sed -> Net)
    ax = axes[0]
    base_ch4 = m["baseline_totals"]["CH4_tg_yr"]
    d245 = m["end_century_decomposition"]["SSP2-4.5"]
    unmit = d245["coupled"]["CH4_tg_yr"]
    mit245 = m["mitigation"]["by_ssp"]["SSP2-4.5"]
    net_mit = mit245["combined_package"]["mitigated_ch4_tg_yr"]

    # Proportional allocation of combined abatement across the 3 levers for exact waterfall closure
    raw_av = [
        mit245["mechanical_aeration"]["avoided_ch4_tg_yr"],
        mit245["fcr_optimization"]["avoided_ch4_tg_yr"],
        mit245["sediment_removal"]["avoided_ch4_tg_yr"],
    ]
    tot_av = mit245["combined_package"]["avoided_ch4_tg_yr"]
    alloc_av = [v * (tot_av / sum(raw_av)) for v in raw_av]

    steps = ["Base", "+Warm", "+Exp.", "−Aer.", "−FCR", "−Desl.", "Mitig."]
    vals = [
        base_ch4,
        d245["delta_ch4_climate_tg_yr"],
        d245["delta_ch4_expansion_tg_yr"] + d245["delta_ch4_interaction_tg_yr"],
        -alloc_av[0],
        -alloc_av[1],
        -alloc_av[2],
        net_mit,
    ]
    bottoms = [
        0.0,
        base_ch4,
        base_ch4 + d245["delta_ch4_climate_tg_yr"],
        unmit - alloc_av[0],
        unmit - alloc_av[0] - alloc_av[1],
        net_mit,
        0.0,
    ]
    heights = [abs(v) for v in vals]
    cols_w = ["#444444", "#D55E00", "#E69F00", "#009E73", "#56B4E9", "#0072B2", "#006644"]

    xw = np.arange(len(steps))
    ax.bar(xw, heights, bottom=bottoms, width=0.60, color=cols_w, edgecolor="white", linewidth=0.4)
    ax.axhline(base_ch4, color="#444444", lw=0.7, ls=":")
    for xi, h, b, v in zip(xw, heights, bottoms, vals):
        y_txt = b + h + 0.14
        lbl = f"{v:.2f}" if xi in (0, 6) else f"{v:+.2f}"
        ax.text(xi, y_txt, lbl, ha="center", va="bottom", fontsize=5.0, fontweight="bold" if xi in (0, 6) else "normal")
    ax.set_xticks(xw)
    ax.set_xticklabels(steps, fontsize=5.5, rotation=30, ha="right")
    ax.set_ylabel("$\\mathrm{CH_4}$ ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$)")
    ax.set_ylim(0, unmit * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("SSP2-4.5 mitigation bridge", pad=4)
    panel_label(ax, "a", x=-0.20, y=1.12)

    # (b) Cross-SSP unmitigated vs combined mitigated CO2-eq (GWP100)
    ax = axes[1]
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    unmit_eq = [m["end_century_decomposition"][s]["coupled"]["CO2eq100_tg_yr"] for s in ssps]
    mit_eq = [m["mitigation"]["by_ssp"][s]["combined_package"]["mitigated_co2eq100_tg_yr"] for s in ssps]
    xm = np.arange(len(ssps))
    wm = 0.36
    ax.bar(xm - wm / 2, unmit_eq, width=wm, color="#D55E00", alpha=0.85, label="Unmitigated")
    ax.bar(xm + wm / 2, mit_eq, width=wm, color="#009E73", alpha=0.90, label="Combined package")
    ax.axhline(m["baseline_totals"]["CO2eq100_tg_yr"], color="#222222", lw=0.8, ls="--", label="2000–2019 base")
    for xi, u, mt in zip(xm, unmit_eq, mit_eq):
        pct = 100.0 * (u - mt) / u
        y_off = 12 if xi == 1 else 7
        ax.text(xi + wm / 2, mt + y_off, f"−{pct:.0f}%", ha="center", va="bottom", fontsize=5.4, color="#006644", fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([s.replace("SSP", "") for s in ssps], fontsize=6.0)
    ax.set_xlabel("SSP scenario (2080–2099)")
    ax.set_ylabel("Multi-gas forcing ($\\mathrm{Tg\\ CO_2\\text{-}eq\\ yr^{-1}}$)")
    ax.set_ylim(0, max(unmit_eq) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax.set_title("Cross-SSP abatement (GWP100)", pad=4)
    panel_label(ax, "b", x=-0.20, y=1.12)

    # (c) Multi-gas response & trade-off matrix by lever (% change)
    ax = axes[2]
    lev_keys = ["mechanical_aeration", "fcr_optimization", "sediment_removal", "combined_package"]
    lev_lbls = ["Aeration", "FCR opt.", "Desludging", "Combined"]
    reds = m["mitigation"]["lever_fleet_reduction_fractions"]
    ch4_chg = [-reds[k]["CH4"] * 100.0 for k in lev_keys]
    co2_chg = [-reds[k]["CO2"] * 100.0 for k in lev_keys]
    n2o_chg = [-reds[k]["N2O"] * 100.0 for k in lev_keys]
    yl = np.arange(len(lev_keys))
    h = 0.25
    ax.barh(yl - h, ch4_chg, height=h, color=GAS_COLORS["CH4"], label="$\\mathrm{CH_4}$")
    ax.barh(yl, co2_chg, height=h, color=GAS_COLORS["CO2"], label="$\\mathrm{CO_2}$")
    ax.barh(yl + h, n2o_chg, height=h, color=GAS_COLORS["N2O"], label="$\\mathrm{N_2O}$")
    ax.axvline(0, color="#222222", lw=0.7)
    ax.set_yticks(yl)
    ax.set_yticklabels(lev_lbls, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel("Fleet-wide flux change (%)")
    ax.set_xlim(-62, 16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax.set_title("Multi-gas lever trade-offs", pad=4)
    panel_label(ax, "c", x=-0.22, y=1.12)

    save_dual(fig, out_pdf)


def plot_fig5_uncertainty_and_hotspots(ds_grid: xr.Dataset, m: dict, out_pdf: Path) -> None:
    """Fig. 5: End-of-century SSP5-8.5 warming hotspot map, MC uncertainty convergence, and variance decomposition."""
    fig = plt.figure(figsize=(7.2, 4.35))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.35, 1.0], width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.32)

    # (a) Global delta-CH4 map (SSP5-8.5 2080-2099 minus 2000-2019)
    ax_map = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax_map.add_feature(cfeature.LAND, facecolor="#EFEFEF", edgecolor="none", zorder=1)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#555555", zorder=2)
    ax_map.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#AAAAAA", zorder=2)

    lats = ds_grid["lat"].values
    lons = ds_grid["lon"].values
    d_ch4 = ds_grid["delta_ch4_ssp585_gg_yr"].values
    iy, ix = np.where(d_ch4 > 0)
    vals = d_ch4[iy, ix]
    order = np.argsort(vals)
    sc = ax_map.scatter(
        lons[ix[order]],
        lats[iy[order]],
        c=vals[order],
        s=np.clip(2.0 + 3.0 * np.log1p(vals[order] * 4.0), 2.5, 22.0),
        cmap="magma_r",
        norm=LogNorm(vmin=max(np.percentile(vals, 5), 1e-3), vmax=np.percentile(vals, 99.5)),
        transform=ccrs.PlateCarree(),
        alpha=0.88,
        edgecolors="none",
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax_map, orientation="vertical", fraction=0.025, pad=0.02, shrink=0.85)
    cbar.set_label("$\\Delta\\mathrm{CH_4}$ SSP5-8.5 ($\\mathrm{Gg\\ yr^{-1}\\ cell^{-1}}$)", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.0)
    ax_map.set_title("Projected end-of-century $\\mathrm{CH_4}$ amplification under SSP5-8.5 (2080–2099 minus 2000–2019)", pad=6)
    fig.text(0.06, 0.92, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")

    # (b) Monte Carlo 95% CI & IQR comparison across pathways (forest/interval summary)
    ax_mc = fig.add_subplot(gs[1, 0])
    mc = m["monte_carlo"]
    items = [
        ("Baseline (2000–19)", mc["baseline"]["CH4_tg_yr"], "#222222"),
        ("SSP1-2.6 (2080–99)", mc["end_century_by_ssp"]["SSP1-2.6"]["CH4_tg_yr"], SSP_COLORS["SSP1-2.6"]),
        ("SSP2-4.5 (2080–99)", mc["end_century_by_ssp"]["SSP2-4.5"]["CH4_tg_yr"], SSP_COLORS["SSP2-4.5"]),
        ("SSP2-4.5 Mitigated", mc["end_century_by_ssp"]["SSP2-4.5"]["CH4_mitigated_combined_tg_yr"], "#006644"),
        ("SSP3-7.0 (2080–99)", mc["end_century_by_ssp"]["SSP3-7.0"]["CH4_tg_yr"], SSP_COLORS["SSP3-7.0"]),
        ("SSP5-8.5 (2080–99)", mc["end_century_by_ssp"]["SSP5-8.5"]["CH4_tg_yr"], SSP_COLORS["SSP5-8.5"]),
    ]
    y_pos = np.arange(len(items))
    for yi, (lbl, st, col) in enumerate(items):
        ax_mc.plot([st["ci95_low"], st["ci95_high"]], [yi, yi], color=col, lw=1.2, alpha=0.75)
        ax_mc.plot([st["iqr_low"], st["iqr_high"]], [yi, yi], color=col, lw=3.6, alpha=0.95)
        ax_mc.scatter([st["mean"]], [yi], color="white", edgecolor=col, s=24, zorder=4, linewidths=1.1)
    ax_mc.set_yticks(y_pos)
    ax_mc.set_yticklabels([i[0] for i in items], fontsize=5.8)
    ax_mc.invert_yaxis()
    ax_mc.set_xlabel("Global pond $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ CH_4\\ yr^{-1}}$; IQR & 95% CI)")
    ax_mc.spines["top"].set_visible(False)
    ax_mc.spines["right"].set_visible(False)
    ax_mc.text(
        0.98,
        0.95,
        f"Regional CV: {mc['converged_regional_cv_pct']:.1f}%\n(vs unstratified {mc['classical_unstratified_ch4_cv_pct']:.0f}%)",
        transform=ax_mc.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
    )
    ax_mc.set_title("Monte Carlo uncertainty ($N=10,000$)", pad=4)
    panel_label(ax_mc, "b", x=-0.26, y=1.12)

    # (c) First-order variance decomposition (SSP2-4.5 vs SSP5-8.5)
    ax_vd = fig.add_subplot(gs[1, 1])
    comps = [
        ("flux_ef", "Field flux EF", "#D55E00"),
        ("cmip6_models", "CMIP6 spread", "#0072B2"),
        ("lcap_mapping", "LCAP mapping", "#009E73"),
        ("ssp_expansion", "SSP expansion", "#E69F00"),
        ("theta_sensitivity", "$\\theta$ sensitivity", "#CC79A7"),
    ]
    v245 = mc["variance_decomposition_ssp245_ch4_pct"]
    v585 = mc["variance_decomposition_ssp585_ch4_pct"]
    y_vd = np.array([0, 1])
    left245, left585 = 0.0, 0.0
    for ck, clbl, col in comps:
        val2 = v245[ck]
        val5 = v585[ck]
        ax_vd.barh(0, val2, left=left245, height=0.48, color=col, label=clbl)
        ax_vd.barh(1, val5, left=left585, height=0.48, color=col)
        if val2 >= 9.0:
            ax_vd.text(left245 + val2 / 2, 0, f"{val2:.0f}%", ha="center", va="center", color="white", fontsize=5.6, fontweight="bold")
        if val5 >= 9.0:
            ax_vd.text(left585 + val5 / 2, 1, f"{val5:.0f}%", ha="center", va="center", color="white", fontsize=5.6, fontweight="bold")
        left245 += val2
        left585 += val5
    ax_vd.set_yticks(y_vd)
    ax_vd.set_yticklabels(["SSP2-4.5\n(2080–99)", "SSP5-8.5\n(2080–99)"], fontsize=6.0)
    ax_vd.set_xlabel("Share of total $\\mathrm{CH_4}$ variance (%)")
    ax_vd.set_xlim(0, 100)
    ax_vd.spines["top"].set_visible(False)
    ax_vd.spines["right"].set_visible(False)
    ax_vd.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=3, fontsize=5.5, handlelength=1.0, columnspacing=0.8)
    ax_vd.set_title("Uncertainty variance decomposition", pad=4)
    panel_label(ax_vd, "c", x=-0.20, y=1.12)

    save_dual(fig, out_pdf)


def plot_ed_fig1_lcap_salinity_overlap(m: dict, out_pdf: Path) -> None:
    """Extended Data Fig. 1: Logistic coastline salinity model & LCAP-HydroLAKES overlap deduction."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.34})
    lcap = m["lcap_diagnostics"]
    sm = lcap["salinity_distance_model"]

    # (a) Logistic distance-to-coastline salinity probability curve
    ax = axes[0]
    d_km = np.geomspace(0.1, 500.0, 200)
    p_mar = 1.0 / (1.0 + np.exp(-(sm["b0"] + sm["b1"] * np.log1p(d_km))))
    ax.plot(d_km, p_mar * 100.0, color="#0072B2", lw=1.8, label="Calibrated logistic $P(\\mathrm{marine})$")
    ax.axvline(sm["d50_km"], color="#D55E00", lw=1.0, ls="--", label=f"$d_{{50}} = {sm['d50_km']:.1f}$ km")
    ax.axhline(50.0, color="#999999", lw=0.6, ls=":")
    ax.axvspan(0.1, sm["d50_km"], color="#009E73", alpha=0.08)
    ax.axvspan(sm["d50_km"], 500.0, color="#0072B2", alpha=0.06)
    ax.set_xscale("log")
    ax.set_xlabel("Geodesic distance to 10 m coastline (km)")
    ax.set_ylabel("Coastal marine/brackish probability (%)")
    ax.set_ylim(-3, 105)
    ax.text(
        0.96,
        0.93,
        f"$n={sm['n_unique_sites']}$ unique sites\n5-fold CV acc = {sm['cv5_accuracy']*100:.1f}%\nMarine med = {sm['marine_median_dist_km']:.2f} km\nFresh med = {sm['freshwater_median_dist_km']:.1f} km",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.7,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=5.8)
    ax.set_title("Coastal vs inland salinity partition", pad=4)
    panel_label(ax, "a", x=-0.16, y=1.10)

    # (b) Top 10 countries freshwater vs marine LCAP area + overlap callout
    ax = axes[1]
    top10 = list(lcap["top15_countries_km2"].items())[:10]
    names = [k for k, _ in top10]
    fr = [v["freshwater_km2"] / 1000.0 for _, v in top10]
    ma = [v["marine_brackish_km2"] / 1000.0 for _, v in top10]
    yi = np.arange(len(names))
    ax.barh(yi, fr, color=SAL_COLORS["freshwater"], label="Freshwater")
    ax.barh(yi, ma, left=fr, color=SAL_COLORS["marine_brackish"], label="Marine/brackish")
    ax.set_yticks(yi)
    ax.set_yticklabels(names, fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlabel("LCAP aquaculture pond area ($10^3\\ \\mathrm{km^2}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=5.8)
    ax.text(
        0.97,
        0.48,
        f"Global LCAP: {lcap['gridded_lcap_total_km2']:,.0f} $\\mathrm{{km^2}}$\nHydroLAKES overlap\ndeducted: {lcap['overlap_deducted_km2']:,.0f} $\\mathrm{{km^2}}$\n({lcap['overlap_pct_of_lcap']:.1f}% of LCAP)",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=5.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF9EC", "edgecolor": "#E69F00"},
    )
    ax.set_title("Top-10 countries by pond area", pad=4)
    panel_label(ax, "b", x=-0.20, y=1.10)

    save_dual(fig, out_pdf)


def plot_ed_fig2_cmip6_and_backfill(ds_temp: xr.Dataset, df_bf: pd.DataFrame, m: dict, out_pdf: Path) -> None:
    """Extended Data Fig. 2: 20-model CMIP6 warming trajectories & CRU-TS 2000-2019 MAT validation."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"wspace": 0.34})

    # (a) 20-model CMIP6 pond-weighted annual warming trajectories
    ax = axes[0]
    base_t = float(ds_temp["baseline_pond_weighted_tas"].mean())
    gcm_tas = ds_temp["gcm_pond_weighted_tas"].values.mean(axis=3)  # (20, 4, 4)
    x = np.arange(5)
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    for s_i, ssp in enumerate(ssps):
        col = SSP_COLORS[ssp]
        dts = np.concatenate([np.zeros((20, 1)), gcm_tas[:, s_i, :] - base_t], axis=1)
        for m_i in range(20):
            ax.plot(x, dts[m_i], color=col, lw=0.35, alpha=0.22)
        mean_dt = dts.mean(axis=0)
        ax.plot(x, mean_dt, color=col, lw=1.7, marker="o", ms=2.6, label=f"{ssp} (+{mean_dt[-1]:.2f}$^{{\\circ}}$C)")
    ax.set_xticks(x)
    ax.set_xticklabels(["00–19", "20–39", "40–59", "60–79", "80–99"], fontsize=6.0)
    ax.set_xlabel("Time period (2000–2099)")
    ax.set_ylabel("Pond-weighted warming $\\Delta T$ ($^{\\circ}\\mathrm{C}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=5.6)
    ax.set_title("20-model CMIP6 aquaculture warming", pad=4)
    panel_label(ax, "a", x=-0.16, y=1.10)

    # (b) CRU-TS 2000-2019 gridded MAT vs Master CSV reported MAT & pending proxy sites
    ax = axes[1]
    rep = df_bf[df_bf["temp_source"] == "reported_site_MAT"]
    pend = df_bf[df_bf["temp_source"] == "regional_climatology_proxy_pending_ERA5"]
    ax.scatter(rep["water_temp_c"], rep["gridded_cruts_2000_2019_mat_c"], color="#0072B2", s=12, alpha=0.65, label=f"Reported MAT ($n={len(rep)}$)")
    ax.scatter(pend["water_temp_c"], pend["gridded_cruts_2000_2019_mat_c"], color="#D55E00", marker="^", s=16, alpha=0.8, label=f"Pending proxy ($n={len(pend)}$)")
    lims = [7, 30]
    ax.plot(lims, lims, color="#333333", lw=0.8, ls="--", label="1:1 line")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Master CSV temperature ($^{\\circ}\\mathrm{C}$)")
    ax.set_ylabel("CRU-TS 4.06 2000–2019 MAT ($^{\\circ}\\mathrm{C}$)")
    mv = m["cmip6_diagnostics"]["master_temp_validation"]
    ax.text(
        0.04,
        0.95,
        f"Reported: $r={mv['reported_mat_r']:.2f}$, RMSE $={mv['reported_mat_rmse_c']:.2f}^{{\\circ}}$C\nPending proxy bias: ${mv['pending_proxy_mean_bias_c']:+.2f}^{{\\circ}}$C",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC"},
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=5.6)
    ax.set_title("Gridded CRU-TS temperature validation", pad=4)
    panel_label(ax, "b", x=-0.18, y=1.10)

    save_dual(fig, out_pdf)


def plot_ed_fig3_spatial_cv(df_master: pd.DataFrame, m: dict, out_pdf: Path) -> None:
    """Extended Data Fig. 3: Out-of-sample 5 deg x 5 deg Spatial Block CV diagnostics."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.60), gridspec_kw={"wspace": 0.34})
    gases = [("CH4", "$\\mathrm{CH_4}$"), ("CO2", "$\\mathrm{CO_2}$"), ("N2O", "$\\mathrm{N_2O}$")]
    for idx, (gas, glbl) in enumerate(gases):
        ax = axes[idx]
        sub = df_master[df_master["gas_species"] == gas].copy().reset_index(drop=True)
        bx = np.floor(sub["longitude"].to_numpy() / 5.0).astype(int)
        by = np.floor(sub["latitude"].to_numpy() / 5.0).astype(int)
        sub["blk"] = [f"{y}_{x}" for y, x in zip(by, bx)]
        yp = np.full(len(sub), np.nan)
        for blk in sub["blk"].unique():
            tm = (sub["blk"] == blk).to_numpy()
            tr, te = sub.loc[~tm], sub.loc[tm]
            if gas == "CH4":
                trp = tr[tr["flux_mg_m2_d"] > 0]
                Xtr = np.column_stack([np.ones(len(trp)), (trp["water_salinity_class"] == "marine_brackish").astype(float), (trp["ecoclimatic_zone"] == "tropical_subtropical").astype(float)])
                ytr = np.log(trp["flux_mg_m2_d"].to_numpy())
                b, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
                cal_cv = float(tr["flux_mg_m2_d"].mean() / np.mean(np.exp(Xtr @ b)))
                Xte = np.column_stack([np.ones(len(te)), (te["water_salinity_class"] == "marine_brackish").astype(float), (te["ecoclimatic_zone"] == "tropical_subtropical").astype(float)])
                yp[tm] = np.exp(Xte @ b) * cal_cv
            else:
                pr = []
                for _, row in te.iterrows():
                    p = tr[(tr["water_salinity_class"] == row["water_salinity_class"]) & (tr["ecoclimatic_zone"] == row["ecoclimatic_zone"])]
                    if len(p) < 5:
                        p = tr[tr["water_salinity_class"] == row["water_salinity_class"]]
                    pr.append(float(p["flux_mg_m2_d"].mean()))
                yp[tm] = pr
        yt = sub["flux_mg_m2_d"].to_numpy()
        for sal in ["freshwater", "marine_brackish"]:
            smask = (sub["water_salinity_class"] == sal).to_numpy()
            ax.scatter(yt[smask], yp[smask], color=SAL_COLORS[sal], s=14, alpha=0.75, label=sal.replace("_", "/") if idx == 0 else None)
        if gas == "CO2":
            ax.set_xscale("symlog", linthresh=50)
            ax.set_yscale("symlog", linthresh=50)
            lims = [-2500, 6000]
            ticks = [-1000, -100, 0, 100, 1000]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
        elif gas == "CH4":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_yscale("symlog", linthresh=1)
            lims = [-20, 3500]
            ticks = [-10, 0, 10, 100, 1000]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
        else:
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_yscale("symlog", linthresh=0.1)
            lims = [-0.05, 50]
            ticks = [0, 0.1, 1, 10]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
        ax.plot(lims, lims, color="#333333", lw=0.7, ls="--")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        cv_m = m["spatial_cv"][gas]["spatial_block_cv"]
        p_str = "p<0.001" if cv_m["spearman_p"] < 0.001 else f"p={cv_m['spearman_p']:.3f}"
        ax.text(
            0.04,
            0.95,
            f"$\\rho={cv_m['spearman_rho']:.2f}$ (${p_str}$)\n$\\log_{{10}}$RMSE $={cv_m['log10_rmse']:.2f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.6,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CCCCCC"},
        )
        ax.set_xlabel(f"Observed {glbl} ($\\mathrm{{mg\\ m^{{-2}}\\ d^{{-1}}}}$)")
        ax.set_ylabel(f"Predicted {glbl} ($\\mathrm{{mg\\ m^{{-2}}\\ d^{{-1}}}}$)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{glbl} 5° Spatial Block CV", pad=4)
        panel_label(ax, chr(ord("a") + idx), x=-0.22, y=1.12)
        if idx == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=5.5)

    save_dual(fig, out_pdf)


def plot_ed_fig4_sensitivity(m: dict, out_pdf: Path) -> None:
    """Extended Data Fig. 4: Structural and parametric sensitivity analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.38})
    sens = m["sensitivity"]
    base_pt = m["baseline_totals"]["CH4_tg_yr"]
    ssp5_pt = m["end_century_decomposition"]["SSP5-8.5"]["coupled"]["CH4_tg_yr"]

    # (a) Baseline CH4 sensitivity
    ax = axes[0]
    cases_b = [
        ("Primary model", base_pt, "#222222"),
        ("Unregularized stratum mean", sens["unregularized_stratum_arithmetic"]["baseline_ch4_tg_yr"], "#0072B2"),
        ("Hard 15 km coastal cutoff", sens["coastal_15km_threshold"]["baseline_ch4_tg_yr"], "#009E73"),
        ("CRU-TS temp backfill", sens["cruts_temp_backfill"]["baseline_ch4_tg_yr"], "#E69F00"),
        ("Winsorized 95th-pct", sens["winsorized_p95_outliers"]["baseline_ch4_tg_yr"], "#D55E00"),
    ]
    yb = np.arange(len(cases_b))
    ax.barh(yb, [c[1] for c in cases_b], height=0.55, color=[c[2] for c in cases_b], alpha=0.85)
    ax.axvline(base_pt, color="#222222", lw=0.8, ls="--")
    for yi, (_, v, _) in enumerate(cases_b):
        diff = 100.0 * (v - base_pt) / base_pt
        tag = f"{v:.2f}" if yi == 0 else f"{v:.2f} ({diff:+.1f}%)"
        ax.text(v + 0.06, yi, tag, va="center", ha="left", fontsize=5.6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85})
    ax.set_yticks(yb)
    ax.set_yticklabels([c[0] for c in cases_b], fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.35)
    ax.set_xlabel("Baseline global pond $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Baseline structural sensitivity", pad=4)
    panel_label(ax, "a", x=-0.38, y=1.10)

    # (b) SSP5-8.5 end-of-century theta & backfill sensitivity
    ax = axes[1]
    cases_f = [
        ("Primary EB regional $\\theta$", ssp5_pt, "#222222"),
        ("High ebullition ($\\theta=1.20$)", sens["high_ebullition_theta_1p20"]["ssp585_end_ch4_tg_yr"], "#D55E00"),
        ("Pure empirical ($\\theta=1.10$)", sens["pure_empirical_theta"]["ssp585_end_ch4_tg_yr"], "#0072B2"),
        ("CRU-TS temp backfill", sens["cruts_temp_backfill"]["ssp585_end_ch4_tg_yr"], "#E69F00"),
    ]
    yf = np.arange(len(cases_f))
    ax.barh(yf, [c[1] for c in cases_f], height=0.52, color=[c[2] for c in cases_f], alpha=0.85)
    ax.axvline(ssp5_pt, color="#222222", lw=0.8, ls="--")
    for yi, (_, v, _) in enumerate(cases_f):
        diff = 100.0 * (v - ssp5_pt) / ssp5_pt
        tag = f"{v:.2f}" if yi == 0 else f"{v:.2f} ({diff:+.1f}%)"
        ax.text(v + 0.14, yi, tag, va="center", ha="left", fontsize=5.6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85})
    ax.set_yticks(yf)
    ax.set_yticklabels([c[0] for c in cases_f], fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 14.5)
    ax.set_xlabel("SSP5-8.5 2080–2099 $\\mathrm{CH_4}$ ($\\mathrm{Tg\\ yr^{-1}}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("End-of-century $\\theta$ sensitivity", pad=4)
    panel_label(ax, "b", x=-0.38, y=1.10)

    save_dual(fig, out_pdf)


def main() -> None:
    with open("config/project_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    summary_path = Path(cfg["paths"]["summary_json"])
    if not summary_path.exists():
        raise FileNotFoundError(f"Run Stage 3 first; missing {summary_path}")

    m = json.loads(summary_path.read_text(encoding="utf-8"))
    df_master = pd.read_csv(cfg["paths"]["master_flux_csv"])
    df_bf = pd.read_csv("data/processed/master_temp_backfill_sensitivity.csv")
    ds_grid = xr.open_dataset(cfg["paths"]["grid_output_nc"])
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")

    # 1. Export SSOT LaTeX macros & Source_Data.xlsx
    write_latex_macros(m, Path(cfg["paths"]["results_macros_tex"]))
    export_source_data_excel(m, df_master, Path(cfg["paths"]["source_data_xlsx"]))

    # 2. Render Main Figures 1-5 & Extended Data Figures 1-4
    fig_dir = Path("output/figures")
    print("[STAGE 4] Rendering Main Figures 1-5 and Extended Data Figures 1-4...")
    plot_fig1_global_baseline(ds_grid, m, fig_dir / "Fig1_Global_Distribution_and_Baseline.pdf")
    plot_fig2_empirical_controls(df_master, m, fig_dir / "Fig2_Empirical_Controls_and_Theta.pdf")
    plot_fig3_ssp_trajectories(m, fig_dir / "Fig3_SSP_Trajectories_and_Drivers.pdf")
    plot_fig4_mitigation(m, fig_dir / "Fig4_Management_Mitigation_Pathways.pdf")
    plot_fig5_uncertainty_and_hotspots(ds_grid, m, fig_dir / "Fig5_Uncertainty_Spatial_Hotspots.pdf")

    plot_ed_fig1_lcap_salinity_overlap(m, fig_dir / "ED_Fig1_LCAP_Overlap_and_Salinity_Model.pdf")
    plot_ed_fig2_cmip6_and_backfill(ds_temp, df_bf, m, fig_dir / "ED_Fig2_CMIP6_20Model_Warming_and_Backfill.pdf")
    plot_ed_fig3_spatial_cv(df_master, m, fig_dir / "ED_Fig3_Spatial_Block_CV_Diagnostics.pdf")
    plot_ed_fig4_sensitivity(m, fig_dir / "ED_Fig4_Sensitivity_Tornado.pdf")

    ds_grid.close()
    ds_temp.close()
    print("[STAGE 4 COMPLETE] All SSOT macros, Source Data, and 9 vector figures exported.")


if __name__ == "__main__":
    main()
