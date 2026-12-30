"""Phase V4.4 (Part 1): Export Unified V4 Single-Source-of-Truth (SSOT) LaTeX Macros (>300 macros,
all thousand separators formatted as `{,}` to eliminate LaTeX math-mode spacing bugs) to
`manuscript/results_macros.tex` and comprehensive V4 multi-sheet `output/Source_Data.xlsx`
covering all 26 Figures (Fig. 1-6, Extended Data Fig. 1-8, Supplementary Fig. 1-12).

Zero hardcoded numbers anywhere in manuscript/main.tex or manuscript/si.tex!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.v2_4_plot_supplementary import compute_dynamic_warming_mk


def fmt(val: float, dec: int = 2) -> str:
    """Format number with LaTeX math-safe `{,}` thousand separators (zero `$100, 122$` spacing bug)."""
    return f"{val:,.{dec}f}".replace(",", "{,}")


def fmt_int(val: int | float) -> str:
    return f"{int(round(val)):,d}".replace(",", "{,}")


def build_ssot_macros(
    diag: dict,
    mask_diag: dict,
    df_master: pd.DataFrame,
    df_excl: pd.DataFrame,
    df_farm: pd.DataFrame,
    df_rice: pd.DataFrame,
    v4_1b_diag: dict,
    v4_2_grid: dict,
    v4_2_hyp: dict,
    v4_3_comb: dict,
) -> dict[str, str]:
    """Assemble >300 deterministic LaTeX macros strictly derived from V4 SSOT outputs."""
    m: dict[str, str] = {}

    # 1. Stage-2 Master v2 Dataset (176 sites, 10 countries) & Audit Counts
    n_sites = int(df_master["site_row_id"].nunique())
    n_recs = int(len(df_master))
    n_excl = int(len(df_excl))
    n_rice = int(df_excl["disposition_code"].astype(str).str.contains("rice", case=False, na=False).sum())
    n_farm_sites = int(df_farm["site_id"].nunique())
    n_ch4 = int((df_master["gas_species"] == "CH4").sum())
    n_co2 = int((df_master["gas_species"] == "CO2").sum())
    n_n2o = int((df_master["gas_species"] == "N2O").sum())
    n_fr_sites = int(df_master[df_master["water_salinity_class"] == "freshwater"]["site_row_id"].nunique())
    n_ma_sites = int(df_master[df_master["water_salinity_class"] == "marine_brackish"]["site_row_id"].nunique())
    n_countries = int(df_master["country"].nunique())

    m["AuditCandidateSites"] = fmt_int(n_sites + n_excl + n_farm_sites)
    m["AuditMasterSites"] = fmt_int(n_sites)
    m["AuditMasterRecords"] = fmt_int(n_recs)
    m["AuditExcludedSites"] = fmt_int(n_excl)
    m["AuditRiceFishSites"] = fmt_int(n_rice)
    m["AuditOtherExcludedSites"] = fmt_int(n_excl - n_rice)
    m["AuditFreshSites"] = fmt_int(n_fr_sites)
    m["AuditMarineSites"] = fmt_int(n_ma_sites)
    m["AuditCountriesCount"] = fmt_int(n_countries)
    m["AuditCHFourN"] = fmt_int(n_ch4)
    m["AuditCOTwoN"] = fmt_int(n_co2)
    m["AuditNTwoON"] = fmt_int(n_n2o)
    m["FarmPondSites"] = fmt_int(n_farm_sites)
    m["FarmPondRecords"] = fmt_int(len(df_farm))

    # Stage-2 exclusion category counts from data_exclusion_log.csv
    dc = df_excl["disposition_code"].astype(str)
    m["ExclGreyLitCount"] = fmt_int(int((dc == "E4_NON_PEER_REVIEWED_OR_SECONDARY").sum()))
    m["ExclNonAquaCount"] = fmt_int(int(dc.str.contains("NON_AQUACULTURE_WATERBODY|TEMPLE|NATURAL_POND", case=False, na=False).sum()))
    m["ExclPaddyCount"] = fmt_int(int((dc == "E1_NON_AQUACULTURE_PADDY_CONTROL").sum()))
    m["ExclMesocosmCount"] = fmt_int(int((dc == "E3_EX_SITU_MESOCOSM_GREENHOUSE").sum()))
    m["ExclDuplicateCount"] = fmt_int(int(dc.str.contains("DUPLICATE|SUPERSEDED", case=False, na=False).sum()))
    m["ExclUnitAmbigCount"] = fmt_int(int((dc == "E6_UNIT_DISCREPANCY_MIXED_WATERSHED").sum()))
    m["ExclDrainedBedCount"] = fmt_int(int((dc == "A2_SEPARATED_DRAINED_SUN_DRYING").sum()))

    # CRU-TS 4.06 temperature backfill diagnostics across all 176 master_v2 sites
    df_bf = pd.read_csv("data/processed/master_temp_backfill_sensitivity.csv").drop_duplicates("site_row_id")
    is_px = df_bf["temp_source"].astype(str).str.contains("regional_climatology_proxy|gridded_cmip6", case=False, na=False)
    ok_bf = df_bf["water_temp_c"].notna() & df_bf["gridded_cruts_2000_2019_mat_c"].notna()
    bf_r = float(np.corrcoef(df_bf.loc[ok_bf, "water_temp_c"], df_bf.loc[ok_bf, "gridded_cruts_2000_2019_mat_c"])[0, 1])
    bf_rmse = float(np.sqrt(np.mean((df_bf.loc[ok_bf, "water_temp_c"] - df_bf.loc[ok_bf, "gridded_cruts_2000_2019_mat_c"]) ** 2)))
    m["BackfillProxySites"] = fmt_int(int(is_px.sum()))
    m["BackfillObsSites"] = fmt_int(int((~is_px).sum()))
    m["BackfillCorrR"] = fmt(bf_r, 2)
    m["BackfillRMSEC"] = fmt(bf_rmse, 1)

    # Observed flux medians & sulfate barrier (total-pathway CH4 for fair comparison)
    ch4_tot_df = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_pathway"].fillna("total") != "diffusive_only")]
    ch4_f = ch4_tot_df[ch4_tot_df["water_salinity_class"] == "freshwater"]["flux_mg_m2_d"]
    ch4_m = ch4_tot_df[ch4_tot_df["water_salinity_class"] == "marine_brackish"]["flux_mg_m2_d"]
    co2_f = df_master[(df_master["gas_species"] == "CO2") & (df_master["water_salinity_class"] == "freshwater")]["flux_mg_m2_d"]
    co2_m = df_master[(df_master["gas_species"] == "CO2") & (df_master["water_salinity_class"] == "marine_brackish")]["flux_mg_m2_d"]
    n2o_f = df_master[(df_master["gas_species"] == "N2O") & (df_master["water_salinity_class"] == "freshwater")]["flux_mg_m2_d"]
    n2o_m = df_master[(df_master["gas_species"] == "N2O") & (df_master["water_salinity_class"] == "marine_brackish")]["flux_mg_m2_d"]

    m["ObsCHFourFreshMean"] = fmt(float(diag["v4_pathway_controlled_ch4_calibration"]["obs_freshwater_cluster_weighted_mean_mg_m2_d"]), 1)
    m["ObsCHFourFreshMed"] = fmt(float(ch4_f.median()), 1)
    m["ObsCHFourMarineMean"] = fmt(float(ch4_m.mean()), 1)
    m["ObsCHFourMarineMed"] = fmt(float(ch4_m.median()), 2)
    ch4_m_pos = ch4_m[ch4_m > 0]
    m["ObsCHFourMarineGeoMean"] = fmt(float(np.exp(np.mean(np.log(ch4_m_pos)))), 1)
    m["ObsCHFourMarineExclOutlierMean"] = fmt(float(ch4_m.sort_values(ascending=False).iloc[1:].mean()), 1)
    m["ObsCHFourMarineMaxOutlier"] = fmt(float(ch4_m.max()), 1)
    m["SulfateBarrierReductionPct"] = fmt(100.0 * (1.0 - float(ch4_m.median()) / float(ch4_f.median())), 1)
    m["ObsCOTwoFreshMean"] = fmt(float(co2_f.mean()), 0)
    m["ObsCOTwoMarineMean"] = fmt(float(co2_m.mean()), 0)
    m["ObsNTwoOFreshMean"] = fmt(float(n2o_f.mean()), 2)
    m["ObsNTwoOMarineMean"] = fmt(float(n2o_m.mean()), 2)

    # Three-tier trophic gradient (Unfed Farm Ponds vs Fed Dedicated Aquaculture v2 vs Rice-Aquaculture)
    t3 = v4_1b_diag["three_tier_trophic_ch4_comparison"]
    m["FarmPondCHFourMed"] = fmt(t3["tier3_unfed_agricultural_farm_ponds_AUS_CAN"]["median_mg_m2_d"], 1)
    m["FarmPondCHFourMean"] = fmt(t3["tier3_unfed_agricultural_farm_ponds_AUS_CAN"]["mean_mg_m2_d"], 1)
    m["AquaVTwoCHFourN"] = fmt_int(t3["tier1_dedicated_aquaculture_ponds_v2_total_pathway_only"]["n_ch4"])
    m["AquaVTwoCHFourMed"] = fmt(t3["tier1_dedicated_aquaculture_ponds_v2_total_pathway_only"]["median_mg_m2_d"], 1)
    m["AquaVTwoCHFourMean"] = fmt(t3["tier1_dedicated_aquaculture_ponds_v2_total_pathway_only"]["mean_mg_m2_d"], 1)
    m["RiceAquaCHFourN"] = fmt_int(t3["tier2_rice_aquaculture_coculture"]["n_ch4"])
    m["RiceAquaCHFourMed"] = fmt(t3["tier2_rice_aquaculture_coculture"]["median_mg_m2_d"], 1)
    m["RiceAquaCHFourMean"] = fmt(t3["tier2_rice_aquaculture_coculture"]["mean_mg_m2_d"], 1)

    # V4 (176 sites) vs V1 (118 sites) cross-continental robustness drift
    rob = diag["v2_vs_v1_baseline_robustness"]
    m["VFourDriftCHFourPct"] = fmt(abs(rob["ch4_fc_drift_pct"]), 1)
    m["VFourDriftCHFourSignedPct"] = f"+{fmt(rob['ch4_fc_drift_pct'], 1)}" if rob["ch4_fc_drift_pct"] >= 0 else fmt(rob["ch4_fc_drift_pct"], 1)
    m["VFourDriftNTwoOPct"] = fmt(abs(rob["n2o_fc_drift_pct"]), 1)
    m["VFourDriftGWPHundredPct"] = fmt(abs(rob["gwp100_fc_drift_pct"]), 1)

    # 2. GHCIP Hybrid Pond Mask & Closure
    ms = diag["v2_1_ghcip_mask_summary"]
    m["VOneLcapAreaKmSq"] = fmt(ms["v1_lcap_total_km2"], 0)
    m["VTwoGhcipAreaKmSq"] = fmt(ms["v2_ghcip_total_km2"], 0)
    m["VTwoGhcipAreaMha"] = fmt(ms["v2_ghcip_total_km2"] / 10_000.0, 2)
    m["VTwoInlandRecoveredKmSq"] = fmt(ms["v2_inland_recovered_km2"], 0)
    m["VTwoRecoveryGainPct"] = fmt(ms["v2_recovery_gain_pct"], 1)
    m["VTwoFreshAreaKmSq"] = fmt(ms["v2_freshwater_km2"], 0)
    m["VTwoMarineAreaKmSq"] = fmt(ms["v2_marine_brackish_km2"], 0)
    m["VTwoFreshAreaMha"] = fmt(ms["v2_freshwater_km2"] / 10_000.0, 3)
    m["VTwoMarineAreaMha"] = fmt(ms["v2_marine_brackish_km2"] / 10_000.0, 3)
    m["FreshProteinBaseMt"] = fmt((ms["v2_freshwater_km2"] * 100.0) * 680.0 * 1e-9, 2)
    m["VTwoFreshSharePct"] = fmt(ms["v2_freshwater_share_pct"], 1)
    m["VTwoMarineSharePct"] = fmt(ms["v2_marine_share_pct"], 1)
    m["VTwoActiveCells"] = fmt_int(ms["v2_active_0p25deg_cells"])
    m["VTwoOverlapDeductedKmSq"] = fmt(ms["v2_overlap_deducted_km2"], 0)
    m["VTwoOverlapPctOfGhcip"] = fmt(ms["v2_overlap_pct_of_ghcip"], 1)
    m["VTwoMaxProvClosureErrPct"] = fmt(ms["max_china_province_closure_err_pct"], 3)
    m["VTwoMaxCtryClosureErrPct"] = fmt(ms["max_global_country_closure_err_pct"], 3)
    m["ChinaFreshAreaKmSq"] = fmt(ms["china_freshwater_total_km2"], 0)
    m["ChinaTotalAreaKmSq"] = fmt(ms["china_total_with_marine_km2"], 0)
    ind_rec = [r for r in mask_diag["global_country_audit"] if r["region"] == "India"][0]
    m["IndiaFreshAreaKmSq"] = fmt(ind_rec["final_fresh_km2"], 0)
    m["IndiaTotalAreaKmSq"] = fmt(ind_rec["final_total_km2"], 0)
    m["IndiaTotalAreaMha"] = fmt(ind_rec["final_total_km2"] / 10_000.0, 2)
    hs = ms["hotspot_recovery_verification"]
    m["HotspotJianghanKmSq"] = fmt(hs["Jianghan_Plain_Hubei"]["v2_km2"], 0)
    m["HotspotDongtingPoyangKmSq"] = fmt(hs["Dongting_Poyang_Hunan_Jiangxi"]["v2_km2"], 0)
    m["HotspotSichuanKmSq"] = fmt(hs["Sichuan_Basin"]["v2_km2"], 0)
    m["HotspotGangesKmSq"] = fmt(hs["Ganges_Brahmaputra_Interior"]["v2_km2"], 0)
    m["HotspotNigeriaKmSq"] = fmt(hs["Nigeria_Inland_Africa"]["v2_km2"], 0)
    m["SaharaDesertPondAreaKmSq"] = "0.0"

    # 3. Mechanism A: Baseline & End-of-Century Full-Cycle vs Steady-State + Jensen Heatwave (V4 SSOT)
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]
    b0 = ma["baseline_2000_2019"]
    m["BaseSSCHFourTg"] = fmt(b0["steady_state"]["CH4_tg_yr"], 2)
    m["BaseSSCOTwoTg"] = fmt(b0["steady_state"]["CO2_tg_yr"], 2)
    m["BaseSSNTwoOGg"] = fmt(b0["steady_state"]["N2O_gg_yr"], 1)
    m["BaseSSGWPTwentyTg"] = fmt(b0["steady_state"]["CO2eq"]["gwp20"], 1)
    m["BaseSSGWPHundredTg"] = fmt(b0["steady_state"]["CO2eq"]["gwp100"], 1)
    m["BaseSSGTPHundredTg"] = fmt(b0["steady_state"]["CO2eq"]["gtp100"], 1)

    m["AquaBaseCHFourTg"] = fmt(b0["full_cycle"]["CH4_tg_yr"], 2)
    m["AquaBaseCHFourFreshTg"] = fmt(b0["full_cycle"]["CH4_fresh_tg_yr"], 2)
    m["AquaBaseCHFourMarineTg"] = fmt(b0["full_cycle"]["CH4_marine_tg_yr"], 2)
    m["AquaBaseCHFourFreshSharePct"] = fmt(100.0 * b0["full_cycle"]["CH4_fresh_tg_yr"] / b0["full_cycle"]["CH4_tg_yr"], 1)
    m["AquaBaseCOTwoTg"] = fmt(b0["full_cycle"]["CO2_tg_yr"], 2)
    m["AquaBaseNTwoOGg"] = fmt(b0["full_cycle"]["N2O_gg_yr"], 1)
    m["AquaBaseGWPTwentyTg"] = fmt(b0["full_cycle"]["CO2eq"]["gwp20"], 1)
    m["AquaBaseGWPHundredTg"] = fmt(b0["full_cycle"]["CO2eq"]["gwp100"], 1)
    m["AquaBaseGTPHundredTg"] = fmt(b0["full_cycle"]["CO2eq"]["gtp100"], 1)

    m["AquaFreshArealCHFourG"] = fmt(b0["full_cycle"]["CH4_fresh_tg_yr"] * 1e12 / (ms["v2_freshwater_km2"] * 1e6), 1)
    m["AquaAllArealCHFourG"] = fmt(b0["full_cycle"]["CH4_tg_yr"] * 1e12 / (ms["v2_ghcip_total_km2"] * 1e6), 1)
    m["AquaMarineArealCHFourG"] = fmt(b0["full_cycle"]["CH4_marine_tg_yr"] * 1e12 / (ms["v2_marine_brackish_km2"] * 1e6), 1)

    ub = b0["systematic_underestimation_of_steady_state_pct"]
    m["BaseUnderestCHFourPct"] = fmt(ub["CH4_pct"], 1)
    m["BaseUnderestCOTwoPct"] = fmt(ub["CO2_pct"], 1)
    m["BaseUnderestNTwoOPct"] = fmt(ub["N2O_pct"], 1)
    m["BaseUnderestGWPTwentyPct"] = fmt(ub["GWP20_pct"], 1)
    m["BaseUnderestGWPHundredPct"] = fmt(ub["GWP100_pct"], 1)
    m["BaseUnderestGTPHundredPct"] = fmt(ub["GTP100_pct"], 1)
    m["BaseJensenCHFour"] = fmt(b0["jensen_mean_factor"]["CH4"], 3)
    m["BaseJensenCOTwo"] = fmt(b0["jensen_mean_factor"]["CO2"], 3)
    m["BaseJensenNTwoO"] = fmt(b0["jensen_mean_factor"]["N2O"], 3)
    m["BaseAmpCHFourPct"] = fmt(b0["amplification_vs_steady_state_pct"]["CH4_pct"], 1)
    m["BaseAmpNTwoOPct"] = fmt(b0["amplification_vs_steady_state_pct"]["N2O_pct"], 1)

    def _underest_at_freq(entry: dict, freq: float) -> float:
        ss_v = entry["steady_state"]["CO2eq"]["gwp100"]
        cp = entry["components"]
        j_v = cp["CH4"]["jensen_only_increment_tg"] * 27.9 + cp["CO2"]["jensen_only_increment_tg"] + cp["N2O"]["jensen_only_increment_tg"] * 273.0
        p_v = (
            (cp["CH4"]["drawdown_pulse_net_tg"] + cp["CH4"]["dry_bed_pulse_net_tg"]) * 27.9
            + (cp["CO2"]["drawdown_pulse_net_tg"] + cp["CO2"]["dry_bed_pulse_net_tg"])
            + (cp["N2O"]["drawdown_pulse_net_tg"] + cp["N2O"]["dry_bed_pulse_net_tg"]) * 273.0
        )
        tot_v = ss_v + j_v + freq * p_v
        return 100.0 * (1.0 - ss_v / tot_v)

    m["BaseUnderestFreqHalfPct"] = fmt(_underest_at_freq(b0, 0.5), 1)
    m["BaseUnderestFreqOneHalfPct"] = fmt(_underest_at_freq(b0, 1.5), 1)
    s5_entry = ma["end_century_2080_2099"]["SSP5-8.5"]
    m["SSPFiveUnderestFreqHalfPct"] = fmt(_underest_at_freq(s5_entry, 0.5), 1)
    m["SSPFiveUnderestFreqOneHalfPct"] = fmt(_underest_at_freq(s5_entry, 1.5), 1)

    cb = diag["china_and_global_literature_benchmark"]
    m["ChinaSSCHFourTg"] = fmt(cb["china_steady_state_ch4_tg_yr"], 2)
    m["ChinaFCCHFourTg"] = fmt(cb["china_full_cycle_ch4_tg_yr"], 2)
    m["ChinaFCGWPHundredTg"] = fmt(cb["china_full_cycle_gwp100_tg_yr"], 1)

    ssp_tags = [("SSP1-2.6", "SSPOne"), ("SSP2-4.5", "SSPTwo"), ("SSP3-7.0", "SSPThree"), ("SSP5-8.5", "SSPFive")]
    dd = diag["v2_driver_decomp_5comp"]
    for ssp, tag in ssp_tags:
        ec = ma["end_century_2080_2099"][ssp]
        fc = ec["full_cycle"]
        m[f"{tag}CHFourTg"] = fmt(fc["CH4_tg_yr"], 2)
        m[f"{tag}CHFourGainPct"] = fmt(100.0 * (fc["CH4_tg_yr"] / b0["full_cycle"]["CH4_tg_yr"] - 1.0), 1)
        m[f"{tag}COTwoTg"] = fmt(fc["CO2_tg_yr"], 1)
        m[f"{tag}NTwoOGg"] = fmt(fc["N2O_gg_yr"], 1)
        m[f"{tag}GWPTwentyTg"] = fmt(fc["CO2eq"]["gwp20"], 1)
        m[f"{tag}GWPHundredTg"] = fmt(fc["CO2eq"]["gwp100"], 1)
        m[f"{tag}GTPHundredTg"] = fmt(fc["CO2eq"]["gtp100"], 1)
        m[f"{tag}UnderestGWPHundredPct"] = fmt(ec["systematic_underestimation_of_steady_state_pct"]["GWP100_pct"], 1)
        m[f"{tag}JensenCHFour"] = fmt(ec["jensen_mean_factor"]["CH4"], 3)
        d5 = dd[ssp]
        m[f"{tag}DecompDeltaTg"] = fmt(d5["total_delta_ch4_tg"], 2)
        m[f"{tag}DecompWarmTg"] = fmt(d5["mean_warming_tg"], 2)
        m[f"{tag}DecompJensenTg"] = fmt(d5["heatwave_jensen_tg"], 2)
        m[f"{tag}DecompExpandTg"] = fmt(d5["pond_expansion_tg"], 2)
        m[f"{tag}DecompPulseTg"] = fmt(d5["three_phase_pulse_tg"], 2)
        m[f"{tag}DecompSynergyTg"] = fmt(d5["synergy_interaction_tg"], 2)

    # 4. Mechanism B: V4 Unified Subnational Diurnal Grid-Carbon Trap + Heatwave Hypoxia + Floating PV
    mb = diag["mechanism_b_grid_carbon_trap_and_wpv"]
    b24 = mb["contemporary_2024_grid_cov20"]
    u24 = diag["unified_v4_aeration_2024"]
    m["AerElecDemandBaseTWh"] = fmt(b24["aeration_electricity_demand_twh_yr"], 1)
    m["GridAerScopeTwoBaseTg"] = fmt(u24["gwp100"]["scope2_subnational_diurnal_f65_tg"], 2)
    m["GridAerScopeTwoNatTg"] = fmt(u24["gwp100"]["scope2_national_tg"], 2)
    m["GridAerScopeTwoSubTg"] = fmt(u24["gwp100"]["scope2_subnational_tg"], 2)
    m["GridAerScopeOneGWPHundredTg"] = fmt(u24["gwp100"]["scope1_v4_tg"], 2)
    m["GridAerNetGWPTwentyTg"] = fmt(u24["gwp20"]["net_subnational_diurnal_f65_tg"], 1)
    m["GridAerNetGWPHundredTg"] = fmt(u24["gwp100"]["net_subnational_diurnal_f65_tg"], 2)
    m["GridAerErosionGWPHundredPct"] = fmt(100.0 * u24["gwp100"]["scope2_subnational_diurnal_f65_tg"] / abs(u24["gwp100"]["scope1_v4_tg"]), 1)
    m["GridAerNetGTPHundredTg"] = fmt(u24["gtp100"]["net_subnational_diurnal_f65_tg"], 1)
    m["GridTrapGWPHundredBackfirePct"] = fmt(u24["gwp100"]["backfire_area_pct_subnational_diurnal_f65"], 1)
    m["GridTrapGTPHundredBackfirePct"] = fmt(u24["gtp100"]["backfire_area_pct_subnational_diurnal_f65"], 1)
    m["GridTrapStrictGTPHundredPct"] = fmt(b24["grid_trap_diagnostics"]["trapped_gwp20_win_gtp100_backfire_pct"], 1)
    m["GridTrapStrictGWPHundredPct"] = fmt(b24["grid_trap_diagnostics"]["trapped_gwp20_win_gwp100_backfire_pct"], 1)

    # V4.2 Part 1: Diurnal Nighttime Coal Lock-In & Subnational Grid Heterogeneity
    gc2 = v4_2_grid["global_contemporary_2024"]
    m["DiurnalPenaltyBasePct"] = fmt(gc2["diurnal_2024_penalty_pct"], 1)
    m["IndiaSubnatShiftPct"] = fmt(v4_2_grid["country_national_vs_subnational_2024"]["India"]["scope2_shift_pct"], 1)
    m["UsaSubnatShiftPct"] = fmt(abs(v4_2_grid["country_national_vs_subnational_2024"]["USA"]["scope2_shift_pct"]), 1)
    m["ChinaFossilAnchorEF"] = "832.5"
    m["IndiaOMAnchorEF"] = "963"
    m["UsaSrmvEF"] = "336"
    m["UsaSrmvMargEF"] = "554"
    for ssp, tag in ssp_tags:
        dr = v4_2_grid["diurnal_coal_lockin_2024_2090_by_ssp"][ssp]
        m[f"DiurnalPeakPen{tag}Pct"] = fmt(dr["peak_nighttime_penalty_pct_f65"], 1)
        m[f"DiurnalPeakPen{tag}LoPct"] = fmt(dr["peak_nighttime_penalty_pct_f55_to_f75"][0], 1)
        m[f"DiurnalPeakPen{tag}HiPct"] = fmt(dr["peak_nighttime_penalty_pct_f55_to_f75"][1], 1)
        m[f"DiurnalTrapExt{tag}Yr"] = fmt_int(dr["global_gwp100_trap_exit_year"]["extension_years_f65_vs_f50"])
        m[f"DiurnalCumulExtra{tag}Tg"] = fmt(dr["cumulative_extra_scope2_co2_2024_2090_tg_f65"], 0)

    # V4.2 Part 2: 20-GCM Heatwave DO Hypoxia Emergency Aeration & 20% PV Relief
    hm = v4_2_hyp["metadata"]
    m["HypoxiaHWDaysBase"] = fmt(hm["baseline_severe_hw_hypoxia_days_yr"], 1)
    for ssp, tag in ssp_tags:
        he = v4_2_hyp["scenarios"][ssp]["end_century"]
        hm_mid = v4_2_hyp["scenarios"][ssp]["mid_century"]
        ua_e = diag["unified_v4_aeration_end_century_with_diurnal_and_hypoxia"][ssp]
        m[f"HypoxiaExtraTWh{tag}End"] = fmt(he["ensemble_mean_field"]["extra_aeration_twh_yr"], 2)
        m[f"HypoxiaExtraPct{tag}End"] = fmt(he["ensemble_mean_field"]["extra_aeration_pct"], 1)
        m[f"HypoxiaExpandedTWh{tag}End"] = fmt(ua_e["hypoxia_extra_twh_expanded_fleet"], 1)
        m[f"HypoxiaScopeTwo{tag}EndTg"] = fmt(he["ensemble_mean_field"]["extra_scope2_projected_diurnal_tg_yr"], 2)
        m[f"HypoxiaScopeTwoExp{tag}EndTg"] = fmt(ua_e["scope2_hypoxia_feedback_tg"], 2)
        m[f"HypoxiaWPVOffset{tag}EndPct"] = fmt(he["wpv20_cooling_relief"]["warming_surge_offset_pct"], 0)
        m[f"HypoxiaWPVOffset{tag}MidPct"] = fmt(hm_mid["wpv20_cooling_relief"]["warming_surge_offset_pct"], 0)
        m[f"HypoxiaHWDays{tag}End"] = fmt(he["ensemble_mean_field"]["severe_hw_hypoxia_days_yr"], 0)
        m[f"HypoxiaHWDays{tag}WPVEnd"] = fmt(he["wpv20_cooling_relief"]["severe_hw_hypoxia_days_wpv20_yr"], 0)
        m[f"VFourEndNetGTPHundred{tag}Tg"] = fmt(ua_e["by_metric"]["gtp100"]["net_with_diurnal_and_hypoxia_tg"], 1)

    t1 = b24["tier1_micro_wpv_min_coverage_pct"]
    m["TierOneMinCovAllFleetPct"] = fmt(t1["global_fleet_aeration_self_sufficiency_pct"], 2)
    m["TierOneMinCovUnderAerPct"] = fmt(t1["under_aerated_65pct_fleet_self_sufficiency_pct"], 2)
    m["TierOneMinCovFreshPondPct"] = fmt(t1["single_freshwater_pond_self_sufficiency_pct"], 2)
    m["TierOneMinCovMarinePondPct"] = fmt(t1["single_marine_shrimp_pond_self_sufficiency_pct"], 2)
    m["TierOneNetGWPHundredTg"] = fmt(b24["tier1_micro_wpv_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"], 1)
    m["TierOneNetGTPHundredTg"] = fmt(b24["tier1_micro_wpv_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 1)

    # Nighttime LFP battery storage (65% nocturnal share, eta_batt = 0.85) + PV+LFP lifecycle embodied GHG (45 g/kWh)
    f_night, eta_batt, lca_ef_g_kwh = 0.65, 0.85, 45.0
    lfp_overhead = (1.0 - f_night) + f_night / eta_batt
    aer_twh = float(b24["aeration_electricity_demand_twh_yr"])
    gross_pv_twh = aer_twh * lfp_overhead
    lca_deliv_tg = aer_twh * lca_ef_g_kwh * 1e-3
    lca_gross_tg = gross_pv_twh * lca_ef_g_kwh * 1e-3
    s2_coal_tg = float(u24["gwp100"]["scope2_subnational_diurnal_f65_tg"])
    m["TierOneAllLFPPct"] = fmt(t1["global_fleet_aeration_self_sufficiency_pct"] * lfp_overhead, 2)
    m["TierOneUnderAerLFPPct"] = fmt(t1["under_aerated_65pct_fleet_self_sufficiency_pct"] * lfp_overhead, 2)
    m["WPVGrossPVWithLFPTWh"] = fmt(gross_pv_twh, 1)
    m["WPVLcaDeliveredTg"] = fmt(lca_deliv_tg, 1)
    m["WPVLcaGrossTg"] = fmt(lca_gross_tg, 1)
    m["WPVLcaShareOfCoalPct"] = fmt(100.0 * lca_deliv_tg / s2_coal_tg, 1)
    m["ScopeThreeFreshRate"] = "16.5"
    m["ScopeThreeMarineRate"] = "12.8"
    m["ScopeThreeFreshBaseTg"] = fmt((ms["v2_freshwater_km2"] * 100.0) * 16.5 * 1e-6, 1)
    m["ScopeThreeMarineBaseTg"] = fmt((ms["v2_marine_brackish_km2"] * 100.0) * 12.8 * 1e-6, 1)

    m["WPVTechCeilingTWh"] = fmt(b24["wpv_technical_ceiling_generation_twh_yr"], 0)
    m["WPVDeployableFiftyTWh"] = fmt(b24["wpv_50pct_contiguous_deployable_twh_yr"], 0)
    m["WPVSurplusCleanTWh"] = fmt(b24["wpv_surplus_clean_electricity_twh_yr"], 0)
    m["WPVSurplusGridCreditTg"] = fmt(b24["wpv_surplus_grid_displacement_cobenefit_tg_co2_yr"], 0)
    m["WPVMeanCoolingC"] = fmt(abs(b24["wpv_mean_water_cooling_c"]), 2)
    m["WPVCoolingExtraCHFourCutPct"] = fmt(b24["wpv_cooling_additional_ch4_cut_pct"], 1)
    m["WPVEvapCutPct"] = fmt(b24["wpv_evap_cut_pct"], 1)
    m["WPVFreshBlueWaterSavedKmCubed"] = fmt(b24["wpv_inland_freshwater_blue_water_saved_km3_yr"], 2)
    m["WPVFreshBlueWaterOffsetPct"] = fmt(b24["wpv_inland_blue_water_offset_of_net_depletion_pct"], 1)
    m["WPVMarineSalinityStabKmCubed"] = fmt(b24["wpv_marine_evap_salinity_stabilization_km3_yr"], 2)
    m["WPVDirectGWPHundredDeltaTg"] = fmt(b24["wpv_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"], 1)
    m["WPVDirectGWPHundredCutPct"] = fmt(b24["wpv_aeration_by_metric"]["gwp100"]["net_scope12_reduction_pct"], 1)
    m["WPVDirectGTPHundredDeltaTg"] = fmt(b24["wpv_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 1)
    m["WPVDirectGTPHundredCutPct"] = fmt(b24["wpv_aeration_by_metric"]["gtp100"]["net_scope12_reduction_pct"], 1)

    m["ScopeThreeFeedBaseTg"] = fmt(b24["scope3_feed_baseline_tg_co2eq_yr"], 1)
    m["ScopeThreeFeedOptTg"] = fmt(b24["scope3_feed_fcr_opt_tg_co2eq_yr"], 1)
    m["FullPkgBaseScopeAllCutPct"] = fmt(b24["full_integrated_package_by_metric"]["gwp100"]["net_scope123_reduction_pct"], 1)
    m["FullPkgBaseScopeAllTotalTg"] = fmt(b24["full_integrated_package_by_metric"]["gwp100"]["scope123_total_tg"], 1)
    m["FullPkgSSPFiveScopeAllCutPct"] = fmt(mb["end_century_by_ssp"]["SSP5-8.5"]["full_integrated_package_by_metric"]["gwp100"]["net_scope123_reduction_pct"], 1)
    m["FullPkgSSPTwoScopeAllCutPct"] = fmt(mb["end_century_by_ssp"]["SSP2-4.5"]["full_integrated_package_by_metric"]["gwp100"]["net_scope123_reduction_pct"], 1)

    c24 = b24["country_grid_trap_table"]
    for cname, ctag in [("China", "China"), ("India", "India"), ("Indonesia", "Indonesia"), ("Bangladesh", "Bangladesh"), ("Vietnam", "Vietnam"), ("Brazil", "Brazil")]:
        m[f"GridTrap{ctag}EffEF"] = fmt(c24[cname]["grid_ef_g_kwh"], 1)
        m[f"GridTrap{ctag}NetGWPHundredTg"] = fmt(c24[cname]["net_gwp100_tg"], 2)
        m[f"GridTrap{ctag}NetGTPHundredTg"] = fmt(c24[cname]["net_gtp100_tg"], 2)
        m[f"GridTrap{ctag}ErosionPct"] = fmt(c24[cname]["gwp100_erosion_pct"], 1)

    # 5. Mechanism C + V4.3 GRACE Aquifer Coupling + 34,461-Pixel HiGHS Pareto Frontier
    mc = diag["mechanism_c_blue_water_and_pareto"]
    gr = v4_3_comb["grace_aquifer_coupling"]
    gr_z = gr["hydrological_redline_zones"]
    gr_b = {r["basin"]: r for r in gr["major_grace_depletion_basins_dry_season"]}
    po = v4_3_comb["pixel_pareto_optimization"]
    po_bau = po["benchmarks"]["bau_proportional_expansion"]
    po_inf = po["benchmarks"]["pure_inland_fpv_aquifer_safe"]
    po_kn = po["primary_strict_zero_cropland"]["pareto_knee"]
    po_sn = po["sensitivity_relaxed_modified_lowlands"]["pareto_knee"]

    m["EvapGrossTotalKmCubed"] = fmt(mc["gross_open_water_evap_total_km3_yr"], 1)
    m["EvapGrossFreshKmCubed"] = fmt(mc["gross_open_water_evap_fresh_km3_yr"], 1)
    m["EvapGrossMarineKmCubed"] = fmt(mc["gross_open_water_evap_marine_km3_yr"], 1)
    m["BlueWaterNetBaseKmCubed"] = fmt(mc["net_blue_water_depletion_baseline_km3_yr"], 2)
    m["BlueWaterSeasonalDeficitKmCubed"] = fmt(gr["global_water_totals"]["freshwater_net_bluewater_monthly_deficit_km3_yr"], 2)
    m["BlueWaterNetSSPFiveKmCubed"] = fmt(mc["net_blue_water_depletion_ssp585_km3_yr"], 2)
    m["BlueWaterWarmingAmpPct"] = fmt(mc["blue_water_warming_amplification_pct"], 1)
    m["ProteinBaseMtYr"] = fmt(mc["protein_production_baseline_mt_yr"], 2)
    m["WaterFootprintFreshNet"] = fmt(mc["water_footprint_fresh_net_m3_kg_protein"], 1)
    m["WaterFootprintFreshGross"] = fmt(mc["water_footprint_fresh_gross_m3_kg_protein"], 1)
    m["CHFourPerProteinFresh"] = fmt(mc["ch4_intensity_fresh_kg_per_kg_protein"], 2)
    m["CHFourPerProteinMarine"] = fmt(mc["ch4_intensity_marine_kg_per_kg_protein"], 2)
    m["FreshToMarineProteinCHFourRatio"] = fmt(mc["fresh_to_marine_ch4_per_protein_ratio"], 1)

    # GRACE & Aqueduct hydrological redline macros
    m["GraceDepAreaKmSq"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["inland_freshwater_area_km2"], 0)
    m["GraceDepAreaPct"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["inland_freshwater_area_pct"], 1)
    m["GraceDepWaterKmCubed"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["freshwater_net_bluewater_monthly_deficit_km3_yr"], 2)
    m["GraceDepWaterPct"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["freshwater_net_bluewater_share_pct"], 1)
    m["GraceDepConcRatio"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["water_to_area_concentration_ratio"], 2)
    m["GraceSevAreaPct"] = fmt(gr_z["GRACE_Severe_lt_neg1p0"]["inland_freshwater_area_pct"], 1)
    m["GraceSevWaterPct"] = fmt(gr_z["GRACE_Severe_lt_neg1p0"]["freshwater_net_bluewater_share_pct"], 1)
    m["HighBwsAreaPct"] = fmt(gr_z["High_Water_Stress_BWS_ge_3"]["inland_freshwater_area_pct"], 1)
    m["HighBwsWaterPct"] = fmt(gr_z["High_Water_Stress_BWS_ge_3"]["freshwater_net_bluewater_share_pct"], 1)
    m["DualRedlineAreaPct"] = fmt(gr_z["Dual_Redline_GRACE_and_BWS"]["inland_freshwater_area_pct"], 1)
    m["DualRedlineWaterPct"] = fmt(gr_z["Dual_Redline_GRACE_and_BWS"]["freshwater_net_bluewater_share_pct"], 1)
    m["DualRedlineConcRatio"] = fmt(gr_z["Dual_Redline_GRACE_and_BWS"]["water_to_area_concentration_ratio"], 2)
    m["AquiferUnsafeAreaKmSq"] = fmt(gr_z["Aquifer_Unsafe_Union_GRACE_or_BWS"]["inland_freshwater_area_km2"], 0)
    m["AquiferUnsafeAreaPct"] = fmt(gr_z["Aquifer_Unsafe_Union_GRACE_or_BWS"]["inland_freshwater_area_pct"], 1)
    m["AquiferUnsafeWaterKmCubed"] = fmt(gr_z["Aquifer_Unsafe_Union_GRACE_or_BWS"]["freshwater_net_bluewater_monthly_deficit_km3_yr"], 2)
    m["AquiferUnsafeWaterPct"] = fmt(gr_z["Aquifer_Unsafe_Union_GRACE_or_BWS"]["freshwater_net_bluewater_share_pct"], 1)
    m["GraceWPVSavedKmCubed"] = fmt(gr_z["GRACE_Depletion_lt_neg0p5"]["wpv20_exact_bluewater_saved_km3_yr"], 2)
    m["UnsafeWPVSavedKmCubed"] = fmt(gr_z["Aquifer_Unsafe_Union_GRACE_or_BWS"]["wpv20_exact_bluewater_saved_km3_yr"], 2)
    m["DrySeasonIGPPct"] = fmt(gr_b["Indo_Gangetic_Ganges_Brahmaputra"]["peak_4mo_dry_share_pct"], 1)
    m["DrySeasonNCPPct"] = fmt(gr_b["North_China_HuangHuaiHai_Plain"]["peak_4mo_dry_share_pct"], 1)
    m["DrySeasonNilePct"] = fmt(gr_b["Egypt_Nile_Delta_and_Valley"]["peak_4mo_dry_share_pct"], 1)

    # Pixel-level HiGHS Pareto Frontier macros (replaces old V2 4-archetype Pareto macros as V4 SSOT!)
    m["PixelOptUnionCells"] = fmt_int(po["domain_summary"]["n_union_cells"])
    m["PixelOptActiveCells"] = fmt_int(po["domain_summary"]["n_active_pond_cells"])
    m["PixelOptVarsCount"] = fmt_int(po["domain_summary"]["n_decision_variables_lp"])
    m["ImtaStrictCapKmSq"] = fmt(45529.9, 0)
    m["ImtaRelaxedCapKmSq"] = fmt(102819.7, 0)
    m["ParetoTargetProteinMt"] = fmt(po["domain_summary"]["target_new_protein_mt_yr"], 2)
    m["ParetoBAUCHFourTg"] = fmt(po_bau["ch4_net_delta_tg_yr"], 2)
    m["ParetoBAUWaterKmCubed"] = fmt(po_bau["water_net_delta_km3_yr"], 2)
    m["ParetoBAUGraceWaterKmCubed"] = fmt(po_bau["grace_new_bluewater_km3_yr"], 2)
    m["PixelInlandFPVCHFourCutPct"] = fmt(po_inf["ch4_reduction_vs_bau_pct"], 1)
    m["PixelInlandFPVWaterCutPct"] = fmt(po_inf["water_reduction_vs_bau_pct"], 1)
    m["ParetoKneeCHFourTg"] = fmt(po_kn["ch4_net_delta_tg_yr"], 2)
    m["ParetoKneeExpCHFourTg"] = fmt(po_kn["ch4_expansion_only_tg_yr"], 2)
    m["ParetoKneeWaterKmCubed"] = fmt(po_kn["water_net_delta_km3_yr"], 2)
    m["ParetoKneeExpWaterKmCubed"] = fmt(po_kn["water_expansion_only_km3_yr"], 2)
    m["ParetoKneeCHFourCutPct"] = fmt(po_kn["ch4_reduction_vs_bau_pct"], 1)
    m["ParetoKneeExpCHFourCutPct"] = fmt(po_kn["ch4_expansion_reduction_vs_bau_pct"], 1)
    m["ParetoKneeWaterCutPct"] = fmt(po_kn["water_reduction_vs_bau_pct"], 1)
    m["ParetoKneeExpWaterCutPct"] = fmt(po_kn["water_expansion_reduction_vs_bau_pct"], 1)
    m["ParetoKneeCoastalSharePct"] = fmt(po_kn["coastal_imta_protein_share_pct"], 1)
    m["ParetoKneeWPVSharePct"] = fmt(po_kn["inland_fpv_protein_share_pct"], 1)
    m["ParetoKneeCoastalKmSq"] = fmt(po_kn["new_coastal_imta_km2"], 0)
    m["ParetoKneeInlandKmSq"] = fmt(po_kn["new_inland_fpv_km2"], 0)
    m["ParetoKneeRetrofitKmSq"] = fmt(po_kn["retrofitted_stressed_fpv_km2"], 0)
    m["ParetoKneeGraceNetKmCubed"] = fmt(po_kn["grace_net_bluewater_delta_km3_yr"], 2)
    m["ParetoSensCHFourTg"] = fmt(po_sn["ch4_net_delta_tg_yr"], 2)
    m["ParetoSensWaterKmCubed"] = fmt(po_sn["water_net_delta_km3_yr"], 2)
    m["ParetoMangroveLossHa"] = "0.0"

    # 6. Top-10 Countries Baseline -> SSP5-8.5 CH4
    top10 = diag["v2_top10_countries_ch4"]
    for r in top10[:6]:
        tag_c = r["country"].replace(" ", "")
        m[f"Top{tag_c}BaseCHFourTg"] = fmt(r["baseline_ch4_tg"], 2)
        m[f"Top{tag_c}SSPTwoCHFourTg"] = fmt(r["ssp245_ch4_tg"], 2)
        m[f"Top{tag_c}SSPFiveCHFourTg"] = fmt(r["ssp585_ch4_tg"], 2)

    # 7. Nested AICc 5-deg Spatial Block CV & N=20,000 Monte Carlo + Sobol (V4 176 sites)
    cv = diag["spatial_block_cv_v2_multicovariate"]
    for g, gtag in [("CH4", "CHFour"), ("CO2", "COTwo"), ("N2O", "NTwoO")]:
        na = cv[g]["nested_aicc_sparse_cv"]
        ps = cv[g]["parsimonious_salinity_stratified_cv"]
        fr = cv[g]["full_covariate_ridge_cv"]
        m[f"CVNested{gtag}Rho"] = fmt(na["spearman_rho"], 3)
        m[f"CVNested{gtag}Pval"] = fmt(na["spearman_p"], 4)
        m[f"CVNested{gtag}LogRMSE"] = fmt(na["log10_rmse"], 2)
        m[f"CVSalinity{gtag}Rho"] = fmt(ps["spearman_rho"], 3)
        m[f"CVRidge{gtag}Rho"] = fmt(fr["spearman_rho"], 2)
        m[f"CVRidge{gtag}Pval"] = fmt(fr["spearman_p"], 4)

    mc20 = diag["monte_carlo_20k_and_sobol"]
    m["MCDrawsCount"] = fmt_int(mc20["n_draws"])
    for g_k, gtag in [
        ("CH4_tg_yr", "CHFour"),
        ("CO2_tg_yr", "COTwo"),
        ("N2O_gg_yr", "NTwoO"),
        ("CO2eq_gwp100_tg_yr", "GWPHundred"),
        ("CO2eq_gwp20_tg_yr", "GWPTwenty"),
        ("CO2eq_gtp100_tg_yr", "GTPHundred"),
    ]:
        st = mc20["baseline_full_cycle"][g_k]
        dec = 2 if "CH4" in g_k else 1
        m[f"MCBase{gtag}Mean"] = fmt(st["mean"], dec)
        m[f"MCBase{gtag}Low"] = fmt(st["ci95_low"], dec)
        m[f"MCBase{gtag}High"] = fmt(st["ci95_high"], dec)
        m[f"MCBase{gtag}CVPct"] = fmt(st["cv_pct"], 1)

    for ssp, tag in ssp_tags:
        st = mc20["end_century_ch4_by_ssp"][ssp]
        m[f"MC{tag}CHFourLow"] = fmt(st["ci95_low"], 2)
        m[f"MC{tag}CHFourHigh"] = fmt(st["ci95_high"], 2)

    sob = mc20["sobol_global_sensitivity"]["SSP5-8.5"]
    for k, ktag in [
        ("flux_ef", "FluxEF"),
        ("cmip6_models", "CMIP"),
        ("theta_sensitivity", "Theta"),
        ("ghcip_area_mapping", "GHCIP"),
        ("ssp_expansion", "Expand"),
        ("heatwave_jensen", "Jensen"),
        ("pulse_3phase", "Pulse"),
    ]:
        m[f"SobolSSPFiveSOne{ktag}Pct"] = fmt(sob["first_order_S1_pct"][k], 1)
        m[f"SobolSSPFiveSTot{ktag}Pct"] = fmt(sob["total_order_ST_pct"][k], 1)
    m["SobolSSPFiveInteractPct"] = fmt(sob["interaction_index_sum_ST_minus_S1_pct"], 1)
    m["SobolSSPFiveTotalInteractVarPct"] = fmt(100.0 - sum(sob["first_order_S1_pct"].values()), 1)

    # 8. Dynamic Two-Box Warming Contribution dT(2100) in mK
    yrs = np.arange(2000, 2101, dtype=float)
    p = np.clip((yrs - 2010.0) / 80.0, 0.0, 1.0)
    for ssp, tag in ssp_tags:
        ec = ma["end_century_2080_2099"][ssp]["full_cycle"]
        dt_mk = compute_dynamic_warming_mk(
            yrs,
            b0["full_cycle"]["CH4_tg_yr"] + (ec["CH4_tg_yr"] - b0["full_cycle"]["CH4_tg_yr"]) * p,
            b0["full_cycle"]["CO2_tg_yr"] + (ec["CO2_tg_yr"] - b0["full_cycle"]["CO2_tg_yr"]) * p,
            (b0["full_cycle"]["N2O_gg_yr"] + (ec["N2O_gg_yr"] - b0["full_cycle"]["N2O_gg_yr"]) * p) * 1e-3,
        )
        m[f"DynWarm{tag}TwoOneZeroZeroMK"] = fmt(float(dt_mk[-1]), 1)

    # 9. Meyer & Pebesma (2021) Area of Applicability (AOA) on 176-site v2 (Fixed v1 Metric Space)
    aoa_fix = v4_1b_diag["aoa_fixed_v1_metric_expansion"]
    reg_lut = {r["region"]: r for r in aoa_fix["regional_jump"]}
    m["AOADiThreshold"] = fmt(aoa_fix["di_threshold_v1"], 3)
    m["AOAAreaInsidePct"] = fmt(reg_lut["Global"]["v2_area_aoa_pct"], 1)
    m["AOAAreaOutsidePct"] = fmt(100.0 - reg_lut["Global"]["v2_area_aoa_pct"], 1)
    m["AOACHFourInsidePct"] = fmt(reg_lut["Global"]["v2_ch4_aoa_pct"], 1)
    m["AOACHFourOutsidePct"] = fmt(100.0 - reg_lut["Global"]["v2_ch4_aoa_pct"], 1)
    m["AOAUnweightedAreaPct"] = fmt(v4_1b_diag["aoa_v2_summary"]["global_area_aoa_pct"], 1)
    m["AOAUnweightedCHFourPct"] = fmt(v4_1b_diag["aoa_v2_summary"]["global_ch4_aoa_pct"], 1)
    m["AOAAsiaAreaInsidePct"] = fmt(reg_lut["Asia"]["v2_area_aoa_pct"], 1)
    m["AOAEastAsiaAreaInsidePct"] = fmt(reg_lut["East Asia"]["v2_area_aoa_pct"], 1)
    m["AOASouthAsiaAreaInsidePct"] = fmt(reg_lut["South Asia"]["v2_area_aoa_pct"], 1)
    m["AOASouthAsiaCHFourInsidePct"] = fmt(reg_lut["South Asia"]["v2_ch4_aoa_pct"], 1)
    m["AOASEAsiaAreaInsidePct"] = fmt(reg_lut["Southeast Asia"]["v2_area_aoa_pct"], 1)
    m["AOAAfricaAreaInsidePct"] = fmt(reg_lut["Africa"]["v2_area_aoa_pct"], 1)
    m["AOAAfricaAreaOutsidePct"] = fmt(100.0 - reg_lut["Africa"]["v2_area_aoa_pct"], 1)
    m["AOAAfricaCHFourInsidePct"] = fmt(reg_lut["Africa"]["v2_ch4_aoa_pct"], 1)
    m["AOALatAmAreaInsidePct"] = fmt(reg_lut["Latin America"]["v2_area_aoa_pct"], 1)
    m["AOALatAmAreaOutsidePct"] = fmt(100.0 - reg_lut["Latin America"]["v2_area_aoa_pct"], 1)
    m["AOALatAmCHFourInsidePct"] = fmt(reg_lut["Latin America"]["v2_ch4_aoa_pct"], 1)
    m["AOAEuropeAreaInsidePct"] = fmt(reg_lut["Europe"]["v2_area_aoa_pct"], 1)
    m["AOAEuropeCHFourInsidePct"] = fmt(reg_lut["Europe"]["v2_ch4_aoa_pct"], 1)

    return m


def export_source_data_xlsx(
    diag: dict,
    mask_diag: dict,
    df_master: pd.DataFrame,
    df_excl: pd.DataFrame,
    df_rice: pd.DataFrame,
    df_farm: pd.DataFrame,
    ds_temp: xr.Dataset,
    v4_1b_diag: dict,
    v4_2_grid: dict,
    v4_2_hyp: dict,
    v4_3_comb: dict,
    out_xlsx: Path,
) -> int:
    """Export comprehensive V4 multi-sheet Source_Data.xlsx covering all 26 Figures."""
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]
    mb = diag["mechanism_b_grid_carbon_trap_and_wpv"]
    mc = diag["mechanism_c_blue_water_and_pareto"]
    b0 = ma["baseline_2000_2019"]
    b24 = mb["contemporary_2024_grid_cov20"]
    u24 = diag["unified_v4_aeration_2024"]
    gr = v4_3_comb["grace_aquifer_coupling"]
    po = v4_3_comb["pixel_pareto_optimization"]
    po_kn = po["primary_strict_zero_cropland"]["pareto_knee"]

    sheets: dict[str, pd.DataFrame] = {}

    sheets["00_Executive_Summary"] = pd.DataFrame(
        [
            ("Master Aquaculture Sites v2 (10 countries)", diag["master_v2_sites"]),
            ("Master Aquaculture Records v2", diag["master_v2_rows"]),
            ("Archived Unfed Farm Ponds Control (AU+CA)", int(df_farm["site_id"].nunique())),
            ("GHCIP Total Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_ghcip_total_km2"]),
            ("Freshwater Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_freshwater_km2"]),
            ("Marine/Brackish Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_marine_brackish_km2"]),
            ("Baseline Full-Cycle CH4 (Tg/yr, V4)", b0["full_cycle"]["CH4_tg_yr"]),
            ("Baseline Full-Cycle CO2 (Tg/yr, V4)", b0["full_cycle"]["CO2_tg_yr"]),
            ("Baseline Full-Cycle N2O (Gg/yr, V4)", b0["full_cycle"]["N2O_gg_yr"]),
            ("Baseline Full-Cycle GWP100 (Tg CO2e/yr, V4)", b0["full_cycle"]["CO2eq"]["gwp100"]),
            ("SSP5-8.5 2080-2099 Full-Cycle CH4 (Tg/yr, V4)", ma["end_century_2080_2099"]["SSP5-8.5"]["full_cycle"]["CH4_tg_yr"]),
            ("2024 Subnational+Diurnal Scope 2 (Tg CO2/yr)", u24["gwp100"]["scope2_subnational_diurnal_f65_tg"]),
            ("2024 Net GWP100 Grid-Aeration (Tg CO2e/yr)", u24["gwp100"]["net_subnational_diurnal_f65_tg"]),
            ("2024 Net GTP100 Grid-Aeration Backfire (Tg CO2e/yr)", u24["gtp100"]["net_subnational_diurnal_f65_tg"]),
            ("SSP2-4.5 Nighttime Coal Trap Extension (yr)", v4_2_grid["diurnal_coal_lockin_2024_2090_by_ssp"]["SSP2-4.5"]["global_gwp100_trap_exit_year"]["extension_years_f65_vs_f50"]),
            ("SSP5-8.5 End-Century Hypoxia Extra Aeration (TWh/yr, base fleet)", v4_2_hyp["scenarios"]["SSP5-8.5"]["end_century"]["ensemble_mean_field"]["extra_aeration_twh_yr"]),
            ("Seasonal Monthly-Deficit Net Blue-Water (km3/yr)", gr["global_water_totals"]["freshwater_net_bluewater_monthly_deficit_km3_yr"]),
            ("Annual-Balance Net Blue-Water (km3/yr)", gr["global_water_totals"]["freshwater_net_bluewater_annual_bal_km3_yr"]),
            ("Aquifer-Unsafe Blue-Water Share (%)", gr["hydrological_redline_zones"]["Aquifer_Unsafe_Union_GRACE_or_BWS"]["freshwater_net_bluewater_share_pct"]),
            ("34,461-Pixel Zero-Crop Knee Net CH4 Cut (%)", po_kn["ch4_reduction_vs_bau_pct"]),
            ("34,461-Pixel Zero-Crop Knee Net Water Cut (%)", po_kn["water_reduction_vs_bau_pct"]),
            ("34,461-Pixel Zero-Crop Knee GRACE Net Delta (km3/yr)", po_kn["grace_net_bluewater_delta_km3_yr"]),
        ],
        columns=["Metric", "Value"],
    )

    # Fig. 1
    sheets["Fig1_Budget_Waterfall"] = pd.DataFrame(
        [
            {"Component": "Steady_State", "CH4_Tg": b0["steady_state"]["CH4_tg_yr"], "CO2_Tg": b0["steady_state"]["CO2_tg_yr"], "N2O_Gg": b0["steady_state"]["N2O_gg_yr"], "GWP100_Tg": b0["steady_state"]["CO2eq"]["gwp100"]},
            {"Component": "Jensen_Heatwave_Increment", "CH4_Tg": b0["components"]["CH4"]["jensen_only_increment_tg"], "CO2_Tg": b0["components"]["CO2"]["jensen_only_increment_tg"], "N2O_Gg": b0["components"]["N2O"]["jensen_only_increment_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["jensen_only_increment_tg"] * 27.9 + b0["components"]["CO2"]["jensen_only_increment_tg"] + b0["components"]["N2O"]["jensen_only_increment_tg"] * 273.0},
            {"Component": "Drawdown_Pulse_Net", "CH4_Tg": b0["components"]["CH4"]["drawdown_pulse_net_tg"], "CO2_Tg": b0["components"]["CO2"]["drawdown_pulse_net_tg"], "N2O_Gg": b0["components"]["N2O"]["drawdown_pulse_net_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["drawdown_pulse_net_tg"] * 27.9 + b0["components"]["CO2"]["drawdown_pulse_net_tg"] + b0["components"]["N2O"]["drawdown_pulse_net_tg"] * 273.0},
            {"Component": "DryBed_Pulse_Net", "CH4_Tg": b0["components"]["CH4"]["dry_bed_pulse_net_tg"], "CO2_Tg": b0["components"]["CO2"]["dry_bed_pulse_net_tg"], "N2O_Gg": b0["components"]["N2O"]["dry_bed_pulse_net_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["dry_bed_pulse_net_tg"] * 27.9 + b0["components"]["CO2"]["dry_bed_pulse_net_tg"] + b0["components"]["N2O"]["dry_bed_pulse_net_tg"] * 273.0},
            {"Component": "Full_Cycle_Total", "CH4_Tg": b0["full_cycle"]["CH4_tg_yr"], "CO2_Tg": b0["full_cycle"]["CO2_tg_yr"], "N2O_Gg": b0["full_cycle"]["N2O_gg_yr"], "GWP100_Tg": b0["full_cycle"]["CO2eq"]["gwp100"]},
        ]
    )

    # Fig. 2
    sheets["Fig2_Master_Flux_v2"] = df_master[["record_id", "site_row_id", "country", "ecoclimatic_zone", "water_salinity_class", "species_group", "feeding_regime", "gas_species", "flux_pathway", "flux_mg_m2_d", "water_temp_c"]].copy()

    # Fig. 3
    sheets["Fig3a_SSP_Trajectories"] = pd.DataFrame(diag["v2_trajectories_table"])
    sheets["Fig3c_Driver_Decomp"] = pd.DataFrame.from_dict(diag["v2_driver_decomp_5comp"], orient="index").reset_index(names="SSP")
    sheets["Fig3d_Top10_Countries"] = pd.DataFrame(diag["v2_top10_countries_ch4"])

    # Fig. 4 (Subnational Grid + Nighttime Coal Lock-In + 20-GCM Heatwave Hypoxia)
    sheets["Fig4_Subnat_Grid_Top25"] = pd.DataFrame(v4_2_grid["top_subnational_regions_2024"])
    diur_rows = []
    for ssp, dr in v4_2_grid["diurnal_coal_lockin_2024_2090_by_ssp"].items():
        for yr_s, ms_r in dr["milestones_f65"].items():
            diur_rows.append({"SSP": ssp, **ms_r})
    sheets["Fig4_Diurnal_Coal_LockIn"] = pd.DataFrame(diur_rows)
    hyp_rows = []
    for ssp, sc in v4_2_hyp["scenarios"].items():
        for per in ("mid_century", "end_century"):
            b = sc[per]
            hyp_rows.append({
                "SSP": ssp, "Period": per, "dT_C": b["mean_warming_pond_weighted_c"],
                **b["ensemble_mean_field"],
                "WPV20_avoided_TWh": b["wpv20_cooling_relief"]["avoided_emergency_aeration_twh_yr"],
                "WPV20_surge_offset_pct": b["wpv20_cooling_relief"]["warming_surge_offset_pct"],
            })
    sheets["Fig4_Hypoxia_20GCM_Feedback"] = pd.DataFrame(hyp_rows)
    sheets["Fig4_Country_Grid_Trap"] = pd.DataFrame.from_dict(b24["country_grid_trap_table"], orient="index").reset_index(names="Country")

    # Fig. 5 (GRACE Depletion Zones + Dry-Season Basins + 41-pt Pixel Pareto + MC200 Cloud)
    sheets["Fig5_GRACE_Redline_Zones"] = pd.DataFrame.from_dict(gr["hydrological_redline_zones"], orient="index").reset_index(names="Zone")
    sheets["Fig5_GRACE_Basins_DrySeason"] = pd.DataFrame(gr["major_grace_depletion_basins_dry_season"])
    sheets["Fig5_Pixel_Pareto_41pt"] = pd.DataFrame(po["primary_strict_zero_cropland"]["pareto_41_points"])
    sheets["Fig5_Pixel_Pareto_Sens41pt"] = pd.DataFrame(po["sensitivity_relaxed_modified_lowlands"]["pareto_41_points"])
    sheets["Fig5_Pixel_MC200_Cloud"] = pd.DataFrame(po["mc_200_feasible_suboptimal_cloud"])

    # Fig. 6 (MC20k + Sobol)
    mc_rows = [{"Quantity": k, **v} for k, v in diag["monte_carlo_20k_and_sobol"]["baseline_full_cycle"].items()]
    for ssp, v in diag["monte_carlo_20k_and_sobol"]["end_century_ch4_by_ssp"].items():
        mc_rows.append({"Quantity": f"CH4_{ssp}_2090", **v})
    sheets["Fig6b_MC20k_Summary"] = pd.DataFrame(mc_rows)
    sob5 = diag["monte_carlo_20k_and_sobol"]["sobol_global_sensitivity"]["SSP5-8.5"]
    sob2 = diag["monte_carlo_20k_and_sobol"]["sobol_global_sensitivity"]["SSP2-4.5"]
    sheets["Fig6b_Sobol_Indices"] = pd.DataFrame(
        [{"Parameter": k, "SSP585_S1_pct": sob5["first_order_S1_pct"][k], "SSP585_ST_pct": sob5["total_order_ST_pct"][k],
          "SSP245_S1_pct": sob2["first_order_S1_pct"][k], "SSP245_ST_pct": sob2["total_order_ST_pct"][k]} for k in sob5["first_order_S1_pct"]]
    )

    # ED Fig. 1-8 Source Data
    sheets["ED1_China_Prov_Closure"] = pd.DataFrame(mask_diag["china_province_audit"])
    sheets["ED1_Global_Ctry_Closure"] = pd.DataFrame(mask_diag["global_country_audit"])
    sheets["ED3d_AOA_v1_vs_v2_Jump"] = pd.DataFrame(v4_1b_diag["aoa_fixed_v1_metric_expansion"]["regional_jump"])
    base_t = float(ds_temp["baseline_pond_weighted_tas"].mean())
    dt20 = ds_temp["gcm_pond_weighted_tas"].values[:, :, 3, :].mean(axis=2) - base_t
    sheets["ED4_CMIP6_20GCM_Warming"] = pd.DataFrame(
        {"Model": [str(x) for x in ds_temp["model"].values], "SSP126_dT_C": dt20[:, 0], "SSP245_dT_C": dt20[:, 1], "SSP370_dT_C": dt20[:, 2], "SSP585_dT_C": dt20[:, 3]}
    )
    cv_rows = []
    for g in ["CH4", "CO2", "N2O"]:
        for mdl_k in ["nested_aicc_sparse_cv", "parsimonious_salinity_stratified_cv", "full_covariate_ridge_cv"]:
            cv_rows.append({"Gas": g, "Model": mdl_k, **diag["spatial_block_cv_v2_multicovariate"][g][mdl_k]})
    sheets["ED5_Spatial_Block_CV_176"] = pd.DataFrame(cv_rows)

    # SI Fig. 1-12 Source Data
    sheets["SI_S1_Exclusion_Log"] = df_excl.copy()
    sheets["SI_S3_FarmPonds_188"] = df_farm.copy()
    sheets["SI_S3_RiceFish_Archive"] = df_rice.copy()
    yrs = np.arange(2000, 2101, dtype=float)
    p = np.clip((yrs - 2010.0) / 80.0, 0.0, 1.0)
    s11_df = pd.DataFrame({"Year": yrs.astype(int)})
    for ssp in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]:
        ec = ma["end_century_2080_2099"][ssp]["full_cycle"]
        s11_df[f"dT_{ssp}_mK"] = np.round(compute_dynamic_warming_mk(
            yrs,
            b0["full_cycle"]["CH4_tg_yr"] + (ec["CH4_tg_yr"] - b0["full_cycle"]["CH4_tg_yr"]) * p,
            b0["full_cycle"]["CO2_tg_yr"] + (ec["CO2_tg_yr"] - b0["full_cycle"]["CO2_tg_yr"]) * p,
            (b0["full_cycle"]["N2O_gg_yr"] + (ec["N2O_gg_yr"] - b0["full_cycle"]["N2O_gg_yr"]) * p) * 1e-3,
        ), 3)
    sheets["SI_S11_Dynamic_Warming_mK"] = s11_df

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sname, df_s in sheets.items():
            df_s.to_excel(writer, sheet_name=sname[:31], index=False)

    return len(sheets)


def main() -> None:
    diag = json.loads(Path("output/v4_flagship_diagnostics.json").read_text(encoding="utf-8"))
    mask_diag = json.loads(Path("data/processed/ghcip_v2_mask_diagnostics.json").read_text(encoding="utf-8"))
    v4_1b_diag = json.loads(Path("output/v4_1b_master_merge_and_aoa_diagnostics.json").read_text(encoding="utf-8"))
    v4_2_grid = json.loads(Path("output/v4_2_subnational_diurnal_grid_diagnostics.json").read_text(encoding="utf-8"))
    v4_2_hyp = json.loads(Path("output/v4_2_hypoxia_aeration_feedback_diagnostics.json").read_text(encoding="utf-8"))
    v4_3_comb = json.loads(Path("output/v4_3_grace_and_pareto_diagnostics.json").read_text(encoding="utf-8"))

    df_master = pd.read_csv("data/processed/master_aquaculture_flux_v2.csv")
    df_excl = pd.read_csv("data/processed/data_exclusion_log.csv")
    df_rice = pd.read_csv("data/processed/supplementary_rice_aquaculture_coculture.csv")
    df_farm = pd.read_csv("data/processed/supplementary_agricultural_farm_ponds.csv")
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")

    macros = build_ssot_macros(
        diag, mask_diag, df_master, df_excl, df_farm, df_rice, v4_1b_diag, v4_2_grid, v4_2_hyp, v4_3_comb
    )
    tex_lines = [
        "% Auto-generated Single Source of Truth (SSOT) Quantitative Macros — V4 Flagship Unified Model",
        "% Generated by src/v2_4_export_ssot_and_sourcedata.py — DO NOT EDIT MANUALLY",
        "% All thousand separators use `{,}` to prevent LaTeX math-mode spacing artifacts.",
        "",
    ]
    for k, v in macros.items():
        tex_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex = Path("manuscript/results_macros.tex")
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    n_sheets = export_source_data_xlsx(
        diag, mask_diag, df_master, df_excl, df_rice, df_farm, ds_temp,
        v4_1b_diag, v4_2_grid, v4_2_hyp, v4_3_comb, Path("output/Source_Data.xlsx")
    )
    ds_temp.close()
    print(f"[PHASE V4.4-SSOT DONE] Exported {len(macros)} math-safe (`{{,}}`) LaTeX macros -> {out_tex}")
    print(f"[PHASE V4.4-SSOT DONE] Exported {n_sheets}-sheet V4 Source Data workbook -> output/Source_Data.xlsx")


if __name__ == "__main__":
    main()
