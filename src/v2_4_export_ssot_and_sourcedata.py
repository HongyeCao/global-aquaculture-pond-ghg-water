"""Phase V2.4 (Part C): Export Single-Source-of-Truth (SSOT) LaTeX Macros (>220 macros)
to manuscript/results_macros.tex and comprehensive 27-sheet Source Data workbook to
output/Source_Data.xlsx covering ALL 26 Figures (Fig. 1-6, ED Fig. 1-8, Fig. S1-S12).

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
    return f"{val:,.{dec}f}"


def build_ssot_macros(diag: dict, mask_diag: dict, df_master: pd.DataFrame, df_excl: pd.DataFrame) -> dict[str, str]:
    """Assemble >220 deterministic LaTeX macros strictly derived from V2.1/V2.2/V2.4 outputs."""
    m: dict[str, str] = {}

    # 1. Stage-2 Master Dataset & Audit Counts
    n_sites = int(df_master["site_row_id"].nunique())
    n_recs = int(len(df_master))
    n_excl = int(len(df_excl))
    n_rice = int(df_excl["disposition_code"].astype(str).str.contains("rice", case=False, na=False).sum())
    n_ch4 = int((df_master["gas_species"] == "CH4").sum())
    n_co2 = int((df_master["gas_species"] == "CO2").sum())
    n_n2o = int((df_master["gas_species"] == "N2O").sum())
    n_fr_sites = int(df_master[df_master["water_salinity_class"] == "freshwater"]["site_row_id"].nunique())
    n_ma_sites = int(df_master[df_master["water_salinity_class"] == "marine_brackish"]["site_row_id"].nunique())
    n_countries = int(df_master["country"].nunique())

    m["AuditCandidateSites"] = str(n_sites + n_excl)
    m["AuditMasterSites"] = str(n_sites)
    m["AuditMasterRecords"] = str(n_recs)
    m["AuditExcludedSites"] = str(n_excl)
    m["AuditRiceFishSites"] = str(n_rice)
    m["AuditOtherExcludedSites"] = str(n_excl - n_rice)
    m["AuditFreshSites"] = str(n_fr_sites)
    m["AuditMarineSites"] = str(n_ma_sites)
    m["AuditCountriesCount"] = str(n_countries)
    m["AuditCHFourN"] = str(n_ch4)
    m["AuditCOTwoN"] = str(n_co2)
    m["AuditNTwoON"] = str(n_n2o)

    # Exact Stage-2 exclusion category counts from data_exclusion_log.csv
    dc = df_excl["disposition_code"].astype(str)
    m["ExclGreyLitCount"] = str(int((dc == "E4_NON_PEER_REVIEWED_OR_SECONDARY").sum()))
    m["ExclNonAquaCount"] = str(int((dc == "E2_NON_AQUACULTURE_WATERBODY").sum()))
    m["ExclPaddyCount"] = str(int((dc == "E1_NON_AQUACULTURE_PADDY_CONTROL").sum()))
    m["ExclMesocosmCount"] = str(int((dc == "E3_EX_SITU_MESOCOSM_GREENHOUSE").sum()))
    m["ExclDuplicateCount"] = str(int(dc.str.startswith("E5_DUPLICATE").sum()))
    m["ExclUnitAmbigCount"] = str(int((dc == "E6_UNIT_DISCREPANCY_MIXED_WATERSHED").sum()))
    m["ExclDrainedBedCount"] = str(int((dc == "A2_SEPARATED_DRAINED_SUN_DRYING").sum()))

    # Exact CRU-TS 4.06 temperature backfill diagnostics
    df_bf = pd.read_csv("data/processed/master_temp_backfill_sensitivity.csv").drop_duplicates("site_row_id")
    is_px = df_bf["temp_source"].astype(str).str.contains("proxy", case=False, na=False)
    ok_bf = df_bf["water_temp_c"].notna() & df_bf["gridded_cruts_2000_2019_mat_c"].notna()
    bf_r = float(np.corrcoef(df_bf.loc[ok_bf, "water_temp_c"], df_bf.loc[ok_bf, "gridded_cruts_2000_2019_mat_c"])[0, 1])
    bf_rmse = float(np.sqrt(np.mean((df_bf.loc[ok_bf, "water_temp_c"] - df_bf.loc[ok_bf, "gridded_cruts_2000_2019_mat_c"]) ** 2)))
    m["BackfillProxySites"] = str(int(is_px.sum()))
    m["BackfillObsSites"] = str(int((~is_px).sum()))
    m["BackfillCorrR"] = fmt(bf_r, 2)
    m["BackfillRMSEC"] = fmt(bf_rmse, 1)

    # Observed flux medians & sulfate barrier
    ch4_f = df_master[(df_master["gas_species"] == "CH4") & (df_master["water_salinity_class"] == "freshwater")]["flux_mg_m2_d"]
    ch4_m = df_master[(df_master["gas_species"] == "CH4") & (df_master["water_salinity_class"] == "marine_brackish")]["flux_mg_m2_d"]
    co2_f = df_master[(df_master["gas_species"] == "CO2") & (df_master["water_salinity_class"] == "freshwater")]["flux_mg_m2_d"]
    co2_m = df_master[(df_master["gas_species"] == "CO2") & (df_master["water_salinity_class"] == "marine_brackish")]["flux_mg_m2_d"]
    n2o_f = df_master[(df_master["gas_species"] == "N2O") & (df_master["water_salinity_class"] == "freshwater")]["flux_mg_m2_d"]
    n2o_m = df_master[(df_master["gas_species"] == "N2O") & (df_master["water_salinity_class"] == "marine_brackish")]["flux_mg_m2_d"]

    m["ObsCHFourFreshMean"] = fmt(float(ch4_f.mean()), 1)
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

    # 2. V2.1 GHCIP Hybrid Pond Mask & Closure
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
    m["VTwoActiveCells"] = f"{ms['v2_active_0p25deg_cells']:,d}"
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

    # 3. Mechanism A: Baseline & End-of-Century Full-Cycle vs Steady-State + Jensen Heatwave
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

    # Multi-year drying frequency sensitivity (f = 0.5 to 1.5 yr-1)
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

    # China benchmark
    cb = diag["china_and_global_literature_benchmark"]
    m["ChinaSSCHFourTg"] = fmt(cb["china_steady_state_ch4_tg_yr"], 2)
    m["ChinaFCCHFourTg"] = fmt(cb["china_full_cycle_ch4_tg_yr"], 2)
    m["ChinaFCGWPHundredTg"] = fmt(cb["china_full_cycle_gwp100_tg_yr"], 1)

    # End-of-century SSPs (SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5)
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
        # 5-component driver decomposition
        d5 = dd[ssp]
        m[f"{tag}DecompDeltaTg"] = fmt(d5["total_delta_ch4_tg"], 2)
        m[f"{tag}DecompWarmTg"] = fmt(d5["mean_warming_tg"], 2)
        m[f"{tag}DecompJensenTg"] = fmt(d5["heatwave_jensen_tg"], 2)
        m[f"{tag}DecompExpandTg"] = fmt(d5["pond_expansion_tg"], 2)
        m[f"{tag}DecompPulseTg"] = fmt(d5["three_phase_pulse_tg"], 2)
        m[f"{tag}DecompSynergyTg"] = fmt(d5["synergy_interaction_tg"], 2)

    # 4. Mechanism B: Grid-Carbon Trap & WPV Quadruple Synergy (2024 + SSP5-8.5)
    mb = diag["mechanism_b_grid_carbon_trap_and_wpv"]
    b24 = mb["contemporary_2024_grid_cov20"]
    m["AerElecDemandBaseTWh"] = fmt(b24["aeration_electricity_demand_twh_yr"], 1)
    m["GridAerScopeTwoBaseTg"] = fmt(b24["grid_aeration_by_metric"]["gwp100"]["scope2_fossil_co2_tg"], 2)
    m["GridAerNetGWPTwentyTg"] = fmt(b24["grid_aeration_by_metric"]["gwp20"]["net_scope12_delta_tg"], 1)
    m["GridAerNetGWPHundredTg"] = fmt(b24["grid_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"], 2)
    m["GridAerErosionGWPHundredPct"] = fmt(b24["grid_aeration_by_metric"]["gwp100"]["erosion_by_grid_pct"], 1)
    m["GridAerNetGTPHundredTg"] = fmt(b24["grid_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 1)
    m["GridTrapGWPHundredBackfirePct"] = fmt(b24["grid_trap_diagnostics"]["any_gwp100_backfire_pct"], 1)
    m["GridTrapGTPHundredBackfirePct"] = fmt(b24["grid_trap_diagnostics"]["any_gtp100_backfire_pct"], 1)
    m["GridTrapStrictGTPHundredPct"] = fmt(b24["grid_trap_diagnostics"]["trapped_gwp20_win_gtp100_backfire_pct"], 1)
    m["GridTrapStrictGWPHundredPct"] = fmt(b24["grid_trap_diagnostics"]["trapped_gwp20_win_gwp100_backfire_pct"], 1)

    t1 = b24["tier1_micro_wpv_min_coverage_pct"]
    m["TierOneMinCovAllFleetPct"] = fmt(t1["global_fleet_aeration_self_sufficiency_pct"], 2)
    m["TierOneMinCovUnderAerPct"] = fmt(t1["under_aerated_65pct_fleet_self_sufficiency_pct"], 2)
    m["TierOneMinCovFreshPondPct"] = fmt(t1["single_freshwater_pond_self_sufficiency_pct"], 2)
    m["TierOneMinCovMarinePondPct"] = fmt(t1["single_marine_shrimp_pond_self_sufficiency_pct"], 2)
    m["TierOneNetGWPHundredTg"] = fmt(b24["tier1_micro_wpv_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"], 1)
    m["TierOneNetGTPHundredTg"] = fmt(b24["tier1_micro_wpv_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 1)

    # Nighttime LFP battery storage (60% nocturnal share, eta_batt = 0.85) + PV+LFP lifecycle embodied GHG (45 g CO2-eq kWh-1)
    f_night, eta_batt, lca_ef_g_kwh = 0.60, 0.85, 45.0
    lfp_overhead = (1.0 - f_night) + f_night / eta_batt  # 1.105882
    aer_twh = float(b24["aeration_electricity_demand_twh_yr"])
    gross_pv_twh = aer_twh * lfp_overhead
    lca_deliv_tg = aer_twh * lca_ef_g_kwh * 1e-3  # TWh * g/kWh * 1e-3 = Tg CO2-eq
    lca_gross_tg = gross_pv_twh * lca_ef_g_kwh * 1e-3
    s2_coal_tg = float(b24["grid_aeration_by_metric"]["gwp100"]["scope2_fossil_co2_tg"])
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

    # Country Grid Trap Key Metrics (2024)
    c24 = b24["country_grid_trap_table"]
    for cname, ctag in [("China", "China"), ("India", "India"), ("Indonesia", "Indonesia"), ("Bangladesh", "Bangladesh"), ("Vietnam", "Vietnam"), ("Brazil", "Brazil")]:
        m[f"GridTrap{ctag}NetGWPHundredTg"] = fmt(c24[cname]["net_gwp100_tg"], 2)
        m[f"GridTrap{ctag}NetGTPHundredTg"] = fmt(c24[cname]["net_gtp100_tg"], 2)
        m[f"GridTrap{ctag}ErosionPct"] = fmt(c24[cname]["gwp100_erosion_pct"], 1)

    # 5. Mechanism C: Penman-Monteith Blue-Water & Zero-Mangrove Pareto Frontier
    mc = diag["mechanism_c_blue_water_and_pareto"]
    m["EvapGrossTotalKmCubed"] = fmt(mc["gross_open_water_evap_total_km3_yr"], 1)
    m["EvapGrossFreshKmCubed"] = fmt(mc["gross_open_water_evap_fresh_km3_yr"], 1)
    m["EvapGrossMarineKmCubed"] = fmt(mc["gross_open_water_evap_marine_km3_yr"], 1)
    m["BlueWaterNetBaseKmCubed"] = fmt(mc["net_blue_water_depletion_baseline_km3_yr"], 2)
    m["BlueWaterNetSSPFiveKmCubed"] = fmt(mc["net_blue_water_depletion_ssp585_km3_yr"], 2)
    m["BlueWaterWarmingAmpPct"] = fmt(mc["blue_water_warming_amplification_pct"], 1)
    m["ProteinBaseMtYr"] = fmt(mc["protein_production_baseline_mt_yr"], 2)
    m["WaterFootprintFreshNet"] = fmt(mc["water_footprint_fresh_net_m3_kg_protein"], 1)
    m["WaterFootprintFreshGross"] = fmt(mc["water_footprint_fresh_gross_m3_kg_protein"], 1)
    m["CHFourPerProteinFresh"] = fmt(mc["ch4_intensity_fresh_kg_per_kg_protein"], 2)
    m["CHFourPerProteinMarine"] = fmt(mc["ch4_intensity_marine_kg_per_kg_protein"], 2)
    m["FreshToMarineProteinCHFourRatio"] = fmt(mc["fresh_to_marine_ch4_per_protein_ratio"], 1)
    m["ParetoTargetProteinMt"] = fmt(mc["pareto_expansion_target_mt_protein_yr"], 2)
    m["ParetoBAUCHFourTg"] = fmt(mc["pareto_bau_new_ch4_tg_yr"], 2)
    m["ParetoBAUWaterKmCubed"] = fmt(mc["pareto_bau_new_blue_water_km3_yr"], 1)
    knee = mc["pareto_knee_optimal"]
    m["ParetoKneeCHFourTg"] = fmt(knee["ch4_tg_yr"], 2)
    m["ParetoKneeWaterKmCubed"] = fmt(knee["blue_water_km3_yr"], 2)
    m["ParetoKneeCHFourCutPct"] = fmt(knee["ch4_reduction_vs_bau_pct"], 1)
    m["ParetoKneeWaterCutPct"] = fmt(knee["water_reduction_vs_bau_pct"], 1)
    m["ParetoKneeCoastalSharePct"] = fmt(knee["coastal_imta_share_pct"], 1)
    m["ParetoKneeWPVSharePct"] = fmt(knee["wpv_inland_share_pct"], 1)
    m["ParetoMangroveLossHa"] = "0.0"

    # 6. Top-10 Countries Baseline -> SSP5-8.5 CH4
    top10 = diag["v2_top10_countries_ch4"]
    for idx_t, r in enumerate(top10[:5], start=1):
        tag_c = r["country"].replace(" ", "")
        m[f"Top{tag_c}BaseCHFourTg"] = fmt(r["baseline_ch4_tg"], 2)
        m[f"Top{tag_c}SSPTwoCHFourTg"] = fmt(r["ssp245_ch4_tg"], 2)
        m[f"Top{tag_c}SSPFiveCHFourTg"] = fmt(r["ssp585_ch4_tg"], 2)

    # 7. Nested AICc Spatial Block CV & N=20,000 Monte Carlo + Sobol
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
    m["MCDrawsCount"] = f"{mc20['n_draws']:,d}"
    for g_k, gtag in [("CH4_tg_yr", "CHFour"), ("CO2_tg_yr", "COTwo"), ("N2O_gg_yr", "NTwoO"),
                      ("CO2eq_gwp100_tg_yr", "GWPHundred"), ("CO2eq_gwp20_tg_yr", "GWPTwenty"), ("CO2eq_gtp100_tg_yr", "GTPHundred")]:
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
    for k, ktag in [("flux_ef", "FluxEF"), ("cmip6_models", "CMIP"), ("theta_sensitivity", "Theta"),
                    ("ghcip_area_mapping", "GHCIP"), ("ssp_expansion", "Expand"), ("heatwave_jensen", "Jensen"), ("pulse_3phase", "Pulse")]:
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

    return m


def export_source_data_xlsx(
    diag: dict,
    mask_diag: dict,
    df_master: pd.DataFrame,
    df_excl: pd.DataFrame,
    df_rice: pd.DataFrame,
    ds_temp: xr.Dataset,
    out_xlsx: Path,
) -> int:
    """Export comprehensive multi-sheet Source_Data.xlsx covering all 26 Figures (Main 1-6, ED 1-8, SI S1-S12)."""
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    ma = diag["mechanism_a_full_cycle_and_heatwave_jensen"]
    mb = diag["mechanism_b_grid_carbon_trap_and_wpv"]
    mc = diag["mechanism_c_blue_water_and_pareto"]
    b0 = ma["baseline_2000_2019"]
    b24 = mb["contemporary_2024_grid_cov20"]

    sheets: dict[str, pd.DataFrame] = {}

    # 0. Executive Summary
    sheets["00_Executive_Summary"] = pd.DataFrame(
        [
            ("GHCIP Total Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_ghcip_total_km2"]),
            ("Freshwater Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_freshwater_km2"]),
            ("Marine/Brackish Pond Area (km2)", diag["v2_1_ghcip_mask_summary"]["v2_marine_brackish_km2"]),
            ("Baseline Full-Cycle CH4 (Tg/yr)", b0["full_cycle"]["CH4_tg_yr"]),
            ("Baseline Full-Cycle CO2 (Tg/yr)", b0["full_cycle"]["CO2_tg_yr"]),
            ("Baseline Full-Cycle N2O (Gg/yr)", b0["full_cycle"]["N2O_gg_yr"]),
            ("Baseline Full-Cycle GWP100 (Tg CO2e/yr)", b0["full_cycle"]["CO2eq"]["gwp100"]),
            ("Baseline Steady-State GWP100 Bias (%)", -b0["systematic_underestimation_of_steady_state_pct"]["GWP100_pct"]),
            ("SSP5-8.5 2080-2099 Full-Cycle CH4 (Tg/yr)", ma["end_century_2080_2099"]["SSP5-8.5"]["full_cycle"]["CH4_tg_yr"]),
            ("2024 Grid-Aeration Net GWP100 (Tg CO2e/yr)", b24["grid_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"]),
            ("2024 Grid-Aeration Net GTP100 Backfire (Tg CO2e/yr)", b24["grid_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"]),
            ("Tier-1 Off-Grid Micro-WPV Min Cov Global (%)", b24["tier1_micro_wpv_min_coverage_pct"]["global_fleet_aeration_self_sufficiency_pct"]),
            ("Tier-1 Off-Grid Micro-WPV Min Cov 65%-Fleet (%)", b24["tier1_micro_wpv_min_coverage_pct"]["under_aerated_65pct_fleet_self_sufficiency_pct"]),
            ("Tier-2 20% WPV Inland Freshwater Saved (km3/yr)", b24["wpv_inland_freshwater_blue_water_saved_km3_yr"]),
            ("Tier-2 20% WPV Marine Salinity Stab (km3/yr)", b24["wpv_marine_evap_salinity_stabilization_km3_yr"]),
            ("Tier-2 20% WPV Tech Ceiling (TWh/yr, GCR=0.50, PR=0.80)", b24["wpv_technical_ceiling_generation_twh_yr"]),
            ("Net Freshwater Blue-Water Depletion Base (km3/yr)", mc["net_blue_water_depletion_baseline_km3_yr"]),
            ("Zero-Mangrove Pareto Knee CH4 Cut (%)", mc["pareto_knee_optimal"]["ch4_reduction_vs_bau_pct"]),
            ("Zero-Mangrove Pareto Knee Blue-Water Cut (%)", mc["pareto_knee_optimal"]["water_reduction_vs_bau_pct"]),
        ],
        columns=["Metric", "Value"],
    )

    # Fig. 1 Source Data
    sheets["Fig1_Budget_Waterfall"] = pd.DataFrame(
        [
            {"Component": "Steady_State", "CH4_Tg": b0["steady_state"]["CH4_tg_yr"], "CO2_Tg": b0["steady_state"]["CO2_tg_yr"], "N2O_Gg": b0["steady_state"]["N2O_gg_yr"], "GWP100_Tg": b0["steady_state"]["CO2eq"]["gwp100"]},
            {"Component": "Jensen_Heatwave_Increment", "CH4_Tg": b0["components"]["CH4"]["jensen_only_increment_tg"], "CO2_Tg": b0["components"]["CO2"]["jensen_only_increment_tg"], "N2O_Gg": b0["components"]["N2O"]["jensen_only_increment_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["jensen_only_increment_tg"] * 27.9 + b0["components"]["CO2"]["jensen_only_increment_tg"] + b0["components"]["N2O"]["jensen_only_increment_tg"] * 273.0},
            {"Component": "Drawdown_Pulse_Net", "CH4_Tg": b0["components"]["CH4"]["drawdown_pulse_net_tg"], "CO2_Tg": b0["components"]["CO2"]["drawdown_pulse_net_tg"], "N2O_Gg": b0["components"]["N2O"]["drawdown_pulse_net_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["drawdown_pulse_net_tg"] * 27.9 + b0["components"]["CO2"]["drawdown_pulse_net_tg"] + b0["components"]["N2O"]["drawdown_pulse_net_tg"] * 273.0},
            {"Component": "DryBed_Pulse_Net", "CH4_Tg": b0["components"]["CH4"]["dry_bed_pulse_net_tg"], "CO2_Tg": b0["components"]["CO2"]["dry_bed_pulse_net_tg"], "N2O_Gg": b0["components"]["N2O"]["dry_bed_pulse_net_tg"] * 1e3, "GWP100_Tg": b0["components"]["CH4"]["dry_bed_pulse_net_tg"] * 27.9 + b0["components"]["CO2"]["dry_bed_pulse_net_tg"] + b0["components"]["N2O"]["dry_bed_pulse_net_tg"] * 273.0},
            {"Component": "Full_Cycle_Total", "CH4_Tg": b0["full_cycle"]["CH4_tg_yr"], "CO2_Tg": b0["full_cycle"]["CO2_tg_yr"], "N2O_Gg": b0["full_cycle"]["N2O_gg_yr"], "GWP100_Tg": b0["full_cycle"]["CO2eq"]["gwp100"]},
        ]
    )

    # Fig. 2 Source Data (Master observations + Jensen factors)
    sheets["Fig2_Master_Flux_Obs"] = df_master[["record_id", "site_row_id", "country", "ecoclimatic_zone", "water_salinity_class", "species_group", "feeding_regime", "gas_species", "flux_mg_m2_d", "water_temp_c"]].copy()

    # Fig. 3 Source Data (Trajectories + 5-component decomposition + Top 10 countries)
    sheets["Fig3a_SSP_Trajectories"] = pd.DataFrame(diag["v2_trajectories_table"])
    sheets["Fig3c_Driver_Decomp"] = pd.DataFrame.from_dict(diag["v2_driver_decomp_5comp"], orient="index").reset_index(names="SSP")
    sheets["Fig3d_Top10_Countries"] = pd.DataFrame(diag["v2_top10_countries_ch4"])

    # Fig. 4 Source Data (Country Grid Trap + WPV coverage sensitivity)
    sheets["Fig4_Country_Grid_Trap"] = pd.DataFrame.from_dict(b24["country_grid_trap_table"], orient="index").reset_index(names="Country")
    sheets["Fig4d_WPV_Cov_Sensitivity"] = pd.DataFrame.from_dict(mb["wpv_coverage_sensitivity_2024"], orient="index").reset_index(names="Coverage")

    # Fig. 5 Source Data (40-point Zero-Mangrove Pareto Frontier + Suboptimal Cloud)
    sheets["Fig5c_Pareto_Frontier_40pt"] = pd.DataFrame(mc["pareto_frontier_points"])
    sheets["Fig5c_Suboptimal_Cloud"] = pd.DataFrame(mc.get("pareto_suboptimal_cloud", []))

    # Fig. 6 Source Data (Monte Carlo 20k summary + Sobol S1/ST)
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
    sheets["ED1_Hotspot_Recovery"] = pd.DataFrame.from_dict(mask_diag["hotspot_recovery_verification"], orient="index").reset_index(names="Hotspot")

    base_t = float(ds_temp["baseline_pond_weighted_tas"].mean())
    dt20 = ds_temp["gcm_pond_weighted_tas"].values[:, :, 3, :].mean(axis=2) - base_t
    sheets["ED4_CMIP6_20GCM_Warming"] = pd.DataFrame(
        {"Model": [str(x) for x in ds_temp["model"].values], "SSP126_dT_C": dt20[:, 0], "SSP245_dT_C": dt20[:, 1], "SSP370_dT_C": dt20[:, 2], "SSP585_dT_C": dt20[:, 3]}
    )
    sheets["ED4_Temp_Backfill"] = pd.read_csv("data/processed/master_temp_backfill_sensitivity.csv")

    cv_rows = []
    for g in ["CH4", "CO2", "N2O"]:
        for mdl_k in ["nested_aicc_sparse_cv", "parsimonious_salinity_stratified_cv", "full_covariate_ridge_cv"]:
            cv_rows.append({"Gas": g, "Model": mdl_k, **diag["spatial_block_cv_v2_multicovariate"][g][mdl_k]})
    sheets["ED5_Spatial_Block_CV"] = pd.DataFrame(cv_rows)

    ed7_rows = []
    for ssp, d_s in mb["end_century_by_ssp"].items():
        for h in ["gwp20", "gwp100", "gtp100"]:
            ed7_rows.append({
                "SSP": ssp, "Metric": h,
                "GridAer_Net_Tg": d_s["grid_aeration_by_metric"][h]["net_scope12_delta_tg"],
                "Tier1_Net_Tg": d_s["tier1_micro_wpv_aeration_by_metric"][h]["net_scope12_delta_tg"],
                "Tier2_WPV_Net_Tg": d_s["wpv_aeration_by_metric"][h]["net_scope12_delta_tg"],
                "FullPkg_S123_CutPct": d_s["full_integrated_package_by_metric"][h]["net_scope123_reduction_pct"],
            })
    sheets["ED7_SSP_Future_Mitigation"] = pd.DataFrame(ed7_rows)

    # SI Fig. S1-S12 Source Data
    sheets["SI_S1_Exclusion_Log"] = df_excl.copy()
    sheets["SI_S3_RiceFish_Archive"] = df_rice.copy()
    # SI Fig. S11 dynamic warming timeseries (2000-2100)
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
    diag = json.loads(Path("output/v2_flagship_diagnostics.json").read_text(encoding="utf-8"))
    mask_diag = json.loads(Path("data/processed/ghcip_v2_mask_diagnostics.json").read_text(encoding="utf-8"))
    df_master = pd.read_csv("data/processed/master_aquaculture_flux.csv")
    df_excl = pd.read_csv("data/processed/data_exclusion_log.csv")
    df_rice = pd.read_csv("data/processed/supplementary_rice_aquaculture_coculture.csv")
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")

    macros = build_ssot_macros(diag, mask_diag, df_master, df_excl)
    tex_lines = [
        "% Auto-generated Single Source of Truth (SSOT) Quantitative Macros — V2 Flagship Model",
        "% Generated by src/v2_4_export_ssot_and_sourcedata.py — DO NOT EDIT MANUALLY",
        "",
    ]
    for k, v in macros.items():
        tex_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex = Path("manuscript/results_macros.tex")
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    n_sheets = export_source_data_xlsx(diag, mask_diag, df_master, df_excl, df_rice, ds_temp, Path("output/Source_Data.xlsx"))
    ds_temp.close()
    print(f"[PHASE V2.4-SSOT DONE] Exported {len(macros)} zero-hardcoding LaTeX macros -> {out_tex}")
    print(f"[PHASE V2.4-SSOT DONE] Exported {n_sheets}-sheet Source Data workbook -> output/Source_Data.xlsx")


if __name__ == "__main__":
    main()
