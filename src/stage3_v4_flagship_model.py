"""Phase V4.3 (Part 1): Unified V4 Flagship Global Aquaculture GHG SSOT Model.

Switches the entire empirical-physical pipeline onto the audited, SHA-256 locked
`data/processed/master_aquaculture_flux_v2.csv` (176 independent dedicated aquaculture
pond sites across 10 countries; SHA-256 `cfaac46b2024...`), controlling the
`flux_pathway == diffusive_only` covariate so diffusive-only studies (e.g. Rutegwa 2019)
do not bias total-flux E_20 estimates downward.

Recomputes on a single unified V4 SSOT basis:
  1. Contemporary baseline (2000-2019) & 4 IPCC AR6 SSPs (2080-2099) Full-Cycle (3-Phase +
     Heatwave Jensen) CH4, CO2, N2O and GWP20/GWP100/GTP100 budgets.
  2. Exact V4 (176-site) vs V2 (118-site) baseline robustness audit (% drift).
  3. Unified Mechanism B coupling: V4 Scope 1 aeration mitigation aligned directly with
     Phase V4.2 Subnational Grid Heterogeneity (MEE 2023 + Table 5 832.5, India CEA v22.0
     675/963 OM, USA eGRID2023rev2 SRMV 336/554) + Diurnal Nighttime Coal Lock-In (f_night=0.65)
     + 20-Model CMIP6 Heatwave Hypoxia Emergency Aeration Positive Feedback!
  4. Nested-AICc Sparse Multi-Covariate 5-deg Spatial Block Cross-Validation on v2 (176 sites).
  5. N = 20,000 Stratified Monte Carlo + Exact Saltelli-Sobol Global Sensitivity Decomposition.

Outputs:
  - `output/v4_flagship_gridded_outputs.nc`
  - `output/v4_flagship_diagnostics.json`
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import cartopy.io.shapereader as shpreader
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from src.stage3_global_grid_model import (
    DAYS_IN_MONTH,
    EXPANSION_TIME_WEIGHTS,
    SEASON_TIME_WEIGHTS,
    SSP_EXPANSION_END_CENTURY,
    ZONE_ID_TO_NAME,
    calibrate_empirical_parameters,
    verify_hash_gate,
)
from src.stage3_v2_flagship_model import (
    AERATION_KWH_HA_YR,
    AR6_METRICS,
    SSP_GRID_EF_MULT_2080,
    compute_co2eq_dict,
    evaluate_mechanism_a_full_cycle,
    evaluate_mechanism_b_grid_trap_and_wpv,
    evaluate_mechanism_c_water_and_pareto,
    run_mc20k_and_sobol,
    run_upgraded_multicovariate_spatial_cv,
)
from src.v4_2_subnational_diurnal_grid import (
    compute_diurnal_ef_fields,
    compute_ssp_grid_trajectory_scalar,
)

MASTER_V2_CSV = Path("data/processed/master_aquaculture_flux_v2.csv")
MASTER_V2_SHA = Path("data/processed/master_aquaculture_flux_v2.sha256")
V2_DIAG_JSON = Path("output/v2_flagship_diagnostics.json")
SUBNAT_GRID_NC = Path("data/processed/v4_2_subnational_grid_ef_0p25deg.nc")
HYPOXIA_DIAG_JSON = Path("output/v4_2_hypoxia_aeration_feedback_diagnostics.json")
HYPOXIA_GRID_NC = Path("data/processed/v4_2_hypoxia_feedback_0p25deg.nc")

OUT_V4_NC = Path("output/v4_flagship_gridded_outputs.nc")
OUT_V4_JSON = Path("output/v4_flagship_diagnostics.json")


def verify_v2_master_lock() -> str:
    """Hard SHA-256 verification gate for master_aquaculture_flux_v2.csv."""
    if not MASTER_V2_CSV.exists() or not MASTER_V2_SHA.exists():
        raise FileNotFoundError("master_aquaculture_flux_v2.csv or .sha256 missing; run Phase V4.1b first.")
    expected = MASTER_V2_SHA.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(MASTER_V2_CSV.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch on {MASTER_V2_CSV}: expected {expected}, got {actual}")
    return actual


def build_v4_pathway_controlled_e20(df_v2: pd.DataFrame, cal_base: dict) -> tuple[dict, dict]:
    """Hierarchical 1-deg x DOI spatial-cluster weighted, pathway-controlled, Empirical-Bayes
    CH4 calibration on master_aquaculture_flux_v2.csv (176 sites across 10 countries).

    Eliminates spatial pseudo-replication (e.g., 52 ponds within 2 Brazilian farm clusters in
    10.3389/frwa.2023.1256799) via inverse cluster weights w_i = 1 / n_(doi, 1-deg block),
    controls `flux_pathway == 'diffusive_only'` (Rutegwa et al. 2019), applies Empirical-Bayes
    shrinkage on the log-linear temperature slope toward Bastviken & Johnson (2025) / Aben et al.
    (2017) methanogenesis prior (theta = 1.10 +/- 0.028), and ratio-anchors strictly to the
    cluster-weighted observed total-pathway freshwater mean.
    """
    e20 = copy.deepcopy(cal_base["e20_table"])
    df_ch4 = df_v2[(df_v2["gas_species"].str.upper() == "CH4") & (df_v2["flux_mg_m2_d"] > 0)].copy()
    blk = (
        df_ch4["source_doi"].astype(str)
        + "|"
        + np.floor(df_ch4["latitude"]).astype(int).astype(str)
        + "|"
        + np.floor(df_ch4["longitude"]).astype(int).astype(str)
    )
    w = 1.0 / blk.groupby(blk).transform("count").to_numpy(dtype=float)

    is_marine = (df_ch4["water_salinity_class"].str.lower() == "marine_brackish").astype(float).to_numpy()
    is_diff = (df_ch4["flux_pathway"].fillna("total").str.lower() == "diffusive_only").astype(float).to_numpy()
    t_centered = df_ch4["water_temp_c"].to_numpy(dtype=float) - 20.0
    y = np.log(df_ch4["flux_mg_m2_d"].to_numpy(dtype=float))

    X = np.column_stack([np.ones(len(df_ch4)), is_marine, t_centered, is_diff])
    sw = np.sqrt(w)
    Xw = X * sw[:, np.newaxis]
    yw = y * sw
    b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid_w = yw - Xw @ b
    dof = max(float(np.sum(w)) - X.shape[1], 1.0)
    cov_b = np.linalg.inv(Xw.T @ Xw) * (float(resid_w @ resid_w) / dof)
    se_b2 = float(np.sqrt(max(cov_b[2, 2], 1e-6)))

    # Empirical Bayes shrinkage of spatial temperature slope toward physical methanogenesis prior
    ln_prior = float(np.log(1.10))
    se_prior = 0.025
    b2_eb = float((b[2] / (se_b2 ** 2) + ln_prior / (se_prior ** 2)) / (1.0 / (se_b2 ** 2) + 1.0 / (se_prior ** 2)))
    b2_eb = float(np.clip(b2_eb, 0.0, 0.25))

    # Anchor strictly to cluster-weighted observed total-pathway freshwater mean
    fr_tot_mask = (is_marine == 0.0) & (is_diff == 0.0)
    w_fr = w[fr_tot_mask]
    obs_fr_tot_mean = float(np.sum(w_fr * df_ch4.loc[fr_tot_mask, "flux_mg_m2_d"].to_numpy(dtype=float)) / np.sum(w_fr))
    pred_fr_tot = float(np.sum(w_fr * np.exp(b[0] + b2_eb * t_centered[fr_tot_mask])) / np.sum(w_fr))
    cal_fr = float(obs_fr_tot_mean / max(pred_fr_tot, 1e-9))

    zone_t = {"boreal_arctic": 6.0, "temperate": 16.5, "tropical_subtropical": 24.5}
    for sal, sflag in [("freshwater", 0.0), ("marine_brackish", 1.0)]:
        for z, tz in zone_t.items():
            rate = float(np.exp(b[0] + b[1] * sflag + b2_eb * (tz - 20.0)) * cal_fr)
            e20["CH4"][sal][z]["e20_mean_mg_m2_d"] = round(rate, 4)
            e20["CH4"][sal][z]["source"] = "v4_hierarchical_cluster_eb_pathway_controlled_loglinear"

    cal_info = {
        "n_ch4_obs_v2": int(len(df_ch4)),
        "n_independent_1deg_doi_blocks": int(blk.nunique()),
        "n_freshwater_total_pathway": int(np.sum(fr_tot_mask)),
        "n_diffusive_only_controlled": int(np.sum(is_diff > 0)),
        "obs_freshwater_cluster_weighted_mean_mg_m2_d": round(obs_fr_tot_mean, 3),
        "b0_intercept": round(float(b[0]), 4),
        "b1_marine_log_effect": round(float(b[1]), 4),
        "b2_temp_raw_cluster_wls": round(float(b[2]), 4),
        "b2_temp_eb_posterior": round(b2_eb, 4),
        "implied_theta_ch4_eb": round(float(np.exp(b2_eb)), 4),
        "b3_diffusive_only_log_effect": round(float(b[3]), 4),
        "implied_diffusive_to_total_ratio": round(float(np.exp(b[3])), 4),
        "cal_freshwater_anchor": round(cal_fr, 4),
    }
    return e20, cal_info


def run_v4_pipeline() -> None:
    t0 = time.time()
    with open("config/project_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Verify BOTH v1 (read-only archive) and v2 (active V4 master) SHA-256 locks
    verify_hash_gate(cfg)
    v2_sha = verify_v2_master_lock()
    print(f"[V4.3 SSOT] Verified v1 lock intact AND v2 master lock intact ({v2_sha[:12]}...).")

    df_v2 = pd.read_csv(MASTER_V2_CSV)
    n_sites_v2 = int(df_v2["site_row_id"].nunique())
    n_countries_v2 = int(df_v2["country"].nunique())
    print(f"[V4.3 SSOT] Loaded master_aquaculture_flux_v2.csv: {n_sites_v2} unique sites, {len(df_v2)} rows, {n_countries_v2} countries.")

    ds_ghcip = xr.open_dataset("data/processed/ghcip_global_pond_mask_0p25deg.nc")
    ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")
    ds_met = xr.open_dataset("data/processed/worldclim_meteo_0p25deg.nc")
    ds_sub = xr.open_dataset(SUBNAT_GRID_NC)
    ds_hyp = xr.open_dataset(HYPOXIA_GRID_NC)
    v2_ref = json.loads(V2_DIAG_JSON.read_text(encoding="utf-8"))
    hyp_diag = json.loads(HYPOXIA_DIAG_JSON.read_text(encoding="utf-8"))
    ghcip_diag = json.loads(Path("data/processed/ghcip_v2_mask_diagnostics.json").read_text(encoding="utf-8"))

    # 2. Hierarchical 1-deg x DOI spatial-cluster calibration on v2 (176 sites)
    # Exclude diffusive_only rows from total-flux stratum calibration & collapse multi-pond
    # single-DOI farm blocks (>3 ponds in 1-deg cell, e.g., Brazil 52 ponds in 2 farm complexes)
    # for CO2/N2O stratum means so one single-region survey does not dominate global E_20.
    df_v2_total_path = df_v2[
        ~((df_v2["gas_species"].str.upper() == "CH4") & (df_v2["flux_pathway"].fillna("total").str.lower() == "diffusive_only"))
    ].copy()
    df_v2_blk = df_v2_total_path.copy()
    df_v2_blk["_blk"] = (
        df_v2_blk["source_doi"].astype(str)
        + "|"
        + df_v2_blk["water_salinity_class"].astype(str)
        + "|"
        + df_v2_blk["aeration_status"].astype(str)
        + "|"
        + df_v2_blk["gas_species"].astype(str)
        + "|"
        + np.floor(df_v2_blk["latitude"]).astype(int).astype(str)
        + "|"
        + np.floor(df_v2_blk["longitude"]).astype(int).astype(str)
    )
    # Collapse only heavily clustered single-DOI farm blocks (n > 3 ponds in 1-deg cell)
    blk_counts = df_v2_blk.groupby("_blk")["_blk"].transform("count")
    df_single = df_v2_blk[blk_counts <= 3].drop(columns=["_blk"])
    df_clustered = (
        df_v2_blk[blk_counts > 3]
        .groupby("_blk", as_index=False)
        .agg(
            {
                "site_row_id": "first",
                "source_doi": "first",
                "latitude": "mean",
                "longitude": "mean",
                "country": "first",
                "ecoclimatic_zone": "first",
                "water_salinity_class": "first",
                "aeration_status": "first",
                "gas_species": "first",
                "flux_mg_m2_d": "mean",
                "water_temp_c": "mean",
                "flux_pathway": "first",
            }
        )
        .drop(columns=["_blk"])
    )
    df_v2_hier = pd.concat([df_single[df_clustered.columns], df_clustered], ignore_index=True)

    cal = calibrate_empirical_parameters(df_v2_hier, temp_col="water_temp_c")
    stratum_samples = cal.pop("_stratum_samples")
    e20_table, v4_ch4_cal_info = build_v4_pathway_controlled_e20(df_v2, cal)

    # Rescale CH4 bootstrap pools to match hierarchical pathway-controlled stratum centers
    for sal in ["freshwater", "marine_brackish"]:
        for z in ZONE_ID_TO_NAME.values():
            old_m = cal["e20_table"]["CH4"][sal][z]["e20_mean_mg_m2_d"]
            new_m = e20_table["CH4"][sal][z]["e20_mean_mg_m2_d"]
            if old_m > 0:
                stratum_samples["CH4"][sal][z]["norm_vals"] = stratum_samples["CH4"][sal][z]["norm_vals"] * (new_m / old_m)

    # Empirical-Bayes paired-experiment aeration CH4 multiplier:
    # Combine cross-study v2 multivariable estimate with within-study paired aeration-vs-control
    # experiment in master_v2 (10.1016/j.agee.2022.108016: 15.00 / 26.64 = 0.5631, SE_ln = 0.14)
    # so unpaired extensive Indian village ponds do not confound aeration efficacy!
    aer_mult_raw_v2 = float(cal["multivariable_ch4_model"]["aerated_vs_unaerated_multiplier"])
    df_paired = df_v2[
        (df_v2["source_doi"] == "10.1016/j.agee.2022.108016") & (df_v2["gas_species"].str.upper() == "CH4")
    ]
    paired_aer_ratio = float(
        df_paired.loc[df_paired["aeration_status"] == "aerated", "flux_mg_m2_d"].mean()
        / df_paired.loc[df_paired["aeration_status"] == "unaerated", "flux_mg_m2_d"].mean()
    )
    ln_paired, se_paired = float(np.log(paired_aer_ratio)), 0.14
    ln_raw_v2, se_raw_v2 = float(np.log(max(aer_mult_raw_v2, 0.1))), 0.45
    ln_aer_eb = (ln_paired / (se_paired ** 2) + ln_raw_v2 / (se_raw_v2 ** 2)) / (
        1.0 / (se_paired ** 2) + 1.0 / (se_raw_v2 ** 2)
    )
    aer_ch4_mult = float(np.clip(np.exp(ln_aer_eb), 0.35, 0.85))
    v4_ch4_cal_info["paired_experiment_aer_mult"] = round(paired_aer_ratio, 4)
    v4_ch4_cal_info["raw_cross_study_aer_mult_v2"] = round(aer_mult_raw_v2, 4)
    v4_ch4_cal_info["eb_posterior_aer_mult_v4"] = round(aer_ch4_mult, 4)

    # 3. Extract active GHCIP cells
    lats = ds_ghcip["lat"].values
    lons = ds_ghcip["lon"].values
    area_m2 = ds_ghcip["grid_area_m2"].values.astype(np.float64)
    pf_tot = ds_ghcip["pond_fraction_total"].values.astype(np.float64)
    pf_fr = ds_ghcip["pond_fraction_freshwater"].values.astype(np.float64)
    pf_ma = ds_ghcip["pond_fraction_marine_brackish"].values.astype(np.float64)

    active = pf_tot > 0.0
    iy, ix = np.where(active)
    n_act = len(iy)

    a_fr_act = (pf_fr * area_m2)[active]
    a_ma_act = (pf_ma * area_m2)[active]
    z_act = ds_ghcip["ecoclimatic_zone_id"].values[active]
    ef_nat_act = ds_ghcip["grid_carbon_intensity_g_kwh"].values[active].astype(np.float64)
    ef_sub_act = ds_sub["ef_subnational_2024_g_kwh"].values[active].astype(np.float64)
    ef_anc_act = ds_sub["ef_fossil_anchor_2024_g_kwh"].values[active].astype(np.float64)
    ef_diur24_act = ds_sub["ef_subnational_eff_f65_2024_g_kwh"].values[active].astype(np.float64)
    ctry_act = ds_ghcip["country_id"].values[active]
    lats_act = lats[iy]

    gdf_a0 = gpd.read_file(shpreader.natural_earth("10m", "cultural", "admin_0_countries")).reset_index(drop=True)
    country_names = gdf_a0["ADMIN"].tolist()

    tas_base_act = ds_temp["tas_baseline"].values[:, iy, ix].astype(np.float64)
    lat_fb = (27.0 - 0.65 * np.abs(lats_act))[np.newaxis, :]
    tas_base_act = np.where(np.isfinite(tas_base_act), tas_base_act, lat_fb)

    def extract_met_12(var: str, default: float) -> np.ndarray:
        arr = ds_met[var].values[:, iy, ix].astype(np.float64)
        return np.where(np.isfinite(arr), arr, default)

    srad_act = extract_met_12("srad_kj_m2_d", 15000.0)
    wind_act = extract_met_12("wind_m_s", 2.5)
    vapr_act = extract_met_12("vapr_kpa", 1.5)
    prec_act = extract_met_12("prec_mm_mo", 80.0)
    dtr_act = extract_met_12("dtr_c", 8.0)
    elev_act = ds_met["elev_m"].values[iy, ix].astype(np.float64)
    elev_act = np.where(np.isfinite(elev_act), np.maximum(0.0, elev_act), 100.0)

    season_base_act = ds_ghcip["ice_free_days_baseline"].values[active].astype(np.float64)
    season_ssp_end = {
        "SSP1-2.6": ds_ghcip["ice_free_days_ssp126"].values[active].astype(np.float64),
        "SSP2-4.5": ds_ghcip["ice_free_days_ssp245"].values[active].astype(np.float64),
        "SSP3-7.0": ds_ghcip["ice_free_days_ssp370"].values[active].astype(np.float64),
        "SSP5-8.5": ds_ghcip["ice_free_days_ssp585"].values[active].astype(np.float64),
    }

    # 4. MECHANISM A — Full-Cycle Baseline (2000-2019) & 4 SSPs (2080-2099) on Master v2
    fc_base = evaluate_mechanism_a_full_cycle(
        tas_monthly=tas_base_act,
        tas_base_monthly=tas_base_act,
        dtr_monthly=dtr_act,
        annual_ice_free=season_base_act,
        annual_ice_free_base=season_base_act,
        area_fresh_m2=a_fr_act,
        area_marine_m2=a_ma_act,
        zone_ids=z_act,
        e20_table=e20_table,
    )

    def summarize_mech_a(res: dict) -> dict:
        ss_ch4 = float(res["steady_state"]["CH4_total_tg"].sum())
        ss_co2 = float(res["steady_state"]["CO2_total_tg"].sum())
        ss_n2o = float(res["steady_state"]["N2O_total_tg"].sum())
        fc_ch4 = float(res["full_cycle"]["CH4_total_tg"].sum())
        fc_co2 = float(res["full_cycle"]["CO2_total_tg"].sum())
        fc_n2o = float(res["full_cycle"]["N2O_total_tg"].sum())
        ss_eq = compute_co2eq_dict(ss_ch4, ss_co2, ss_n2o)
        fc_eq = compute_co2eq_dict(fc_ch4, fc_co2, fc_n2o)
        return {
            "steady_state": {
                "CH4_tg_yr": round(ss_ch4, 3),
                "CO2_tg_yr": round(ss_co2, 2),
                "N2O_gg_yr": round(ss_n2o * 1000.0, 2),
                "CO2eq": ss_eq,
            },
            "full_cycle": {
                "CH4_fresh_tg_yr": round(float(res["full_cycle"]["CH4_fresh_tg"].sum()), 3),
                "CH4_marine_tg_yr": round(float(res["full_cycle"]["CH4_marine_tg"].sum()), 3),
                "CH4_tg_yr": round(fc_ch4, 3),
                "CO2_tg_yr": round(fc_co2, 2),
                "N2O_gg_yr": round(fc_n2o * 1000.0, 2),
                "CO2eq": fc_eq,
            },
            "systematic_underestimation_of_steady_state_pct": {
                "CH4_pct": round(100.0 * (fc_ch4 - ss_ch4) / max(fc_ch4, 1e-9), 2),
                "CO2_pct": round(100.0 * (fc_co2 - ss_co2) / max(fc_co2, 1e-9), 2),
                "N2O_pct": round(100.0 * (fc_n2o - ss_n2o) / max(fc_n2o, 1e-9), 2),
                "GWP100_pct": round(100.0 * (fc_eq["gwp100"] - ss_eq["gwp100"]) / max(fc_eq["gwp100"], 1e-9), 2),
                "GWP20_pct": round(100.0 * (fc_eq["gwp20"] - ss_eq["gwp20"]) / max(fc_eq["gwp20"], 1e-9), 2),
                "GTP100_pct": round(100.0 * (fc_eq["gtp100"] - ss_eq["gtp100"]) / max(fc_eq["gtp100"], 1e-9), 2),
            },
            "amplification_vs_steady_state_pct": {
                "CH4_pct": round(100.0 * (fc_ch4 / max(ss_ch4, 1e-9) - 1.0), 2),
                "N2O_pct": round(100.0 * (fc_n2o / max(ss_n2o, 1e-9) - 1.0), 2),
                "GWP100_pct": round(100.0 * (fc_eq["gwp100"] / max(ss_eq["gwp100"], 1e-9) - 1.0), 2),
                "GTP100_pct": round(100.0 * (fc_eq["gtp100"] / max(ss_eq["gtp100"], 1e-9) - 1.0), 2),
            },
            "jensen_mean_factor": res["jensen_mean_factor"],
            "components": {k: {ck: round(cv, 4) for ck, cv in d.items()} for k, d in res["components"].items()},
        }

    mech_a_v4 = {"baseline_2000_2019": summarize_mech_a(fc_base), "end_century_2080_2099": {}}
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    fc_ssp_map = {}
    tas_ssp_end_map = {}
    for s_i, ssp in enumerate(ssps):
        tas_fut = ds_temp["tas_cmip6_mean"].values[s_i, 3][:, iy, ix].astype(np.float64)
        tas_fut = np.where(np.isfinite(tas_fut), tas_fut, tas_base_act)
        tas_ssp_end_map[ssp] = tas_fut
        exp_m = {z: SSP_EXPANSION_END_CENTURY[ssp][z][0] for z in ZONE_ID_TO_NAME.values()}
        fc_s = evaluate_mechanism_a_full_cycle(
            tas_monthly=tas_fut,
            tas_base_monthly=tas_base_act,
            dtr_monthly=dtr_act,
            annual_ice_free=season_ssp_end[ssp],
            annual_ice_free_base=season_base_act,
            area_fresh_m2=a_fr_act,
            area_marine_m2=a_ma_act,
            zone_ids=z_act,
            e20_table=e20_table,
            expansion_mult_by_zone=exp_m,
        )
        fc_ssp_map[ssp] = fc_s
        mech_a_v4["end_century_2080_2099"][ssp] = summarize_mech_a(fc_s)

    # Exact v2 (176 sites) vs v1 (118 sites) robustness comparison
    v1_base = v2_ref["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]["full_cycle"]
    v4_base = mech_a_v4["baseline_2000_2019"]["full_cycle"]
    v2_vs_v1_robustness = {
        "v1_sites": 118,
        "v2_sites": n_sites_v2,
        "ch4_fc_v1_tg_yr": v1_base["CH4_tg_yr"],
        "ch4_fc_v2_tg_yr": v4_base["CH4_tg_yr"],
        "ch4_fc_drift_pct": round(100.0 * (v4_base["CH4_tg_yr"] - v1_base["CH4_tg_yr"]) / v1_base["CH4_tg_yr"], 2),
        "co2_fc_v1_tg_yr": v1_base["CO2_tg_yr"],
        "co2_fc_v2_tg_yr": v4_base["CO2_tg_yr"],
        "co2_fc_drift_pct": round(100.0 * (v4_base["CO2_tg_yr"] - v1_base["CO2_tg_yr"]) / v1_base["CO2_tg_yr"], 2),
        "n2o_fc_v1_gg_yr": v1_base["N2O_gg_yr"],
        "n2o_fc_v2_gg_yr": v4_base["N2O_gg_yr"],
        "n2o_fc_drift_pct": round(100.0 * (v4_base["N2O_gg_yr"] - v1_base["N2O_gg_yr"]) / v1_base["N2O_gg_yr"], 2),
        "gwp100_fc_v1_tg_yr": v1_base["CO2eq"]["gwp100"],
        "gwp100_fc_v2_tg_yr": v4_base["CO2eq"]["gwp100"],
        "gwp100_fc_drift_pct": round(100.0 * (v4_base["CO2eq"]["gwp100"] - v1_base["CO2eq"]["gwp100"]) / v1_base["CO2eq"]["gwp100"], 2),
    }

    # 5. Unified V4 Scope 1 + V4.2 Subnational Diurnal + Heatwave Hypoxia Scope 2 Coupling
    adopt = 0.65
    a_fr_ha = a_fr_act * 1e-4
    a_ma_ha = a_ma_act * 1e-4
    a_tot_ha = a_fr_ha + a_ma_ha
    kwh_aer_base = adopt * (a_fr_ha * AERATION_KWH_HA_YR["freshwater"] + a_ma_ha * AERATION_KWH_HA_YR["marine_brackish"])

    # V4 Scope 1 direct aeration delta (contemporary 2024 baseline on master v2)
    d_ch4_s1 = -adopt * (1.0 - aer_ch4_mult) * fc_base["full_cycle"]["CH4_total_tg"]
    d_n2o_s1 = +adopt * 0.08 * fc_base["full_cycle"]["N2O_total_tg"]
    d_co2_s1 = +adopt * 0.05 * np.maximum(fc_base["full_cycle"]["CO2_total_tg"], 0.0)
    s1_2024_cell = {
        h: d_ch4_s1 * m["CH4"] + d_n2o_s1 * m["N2O"] + d_co2_s1 * m["CO2"]
        for h, m in AR6_METRICS.items()
    }
    s2_nat_2024 = kwh_aer_base * ef_nat_act * 1e-12
    s2_sub_2024 = kwh_aer_base * ef_sub_act * 1e-12
    s2_diur_2024 = kwh_aer_base * ef_diur24_act * 1e-12

    unified_v4_aeration_2024 = {}
    for h in ["gwp20", "gwp100", "gtp100"]:
        s1_tot = float(s1_2024_cell[h].sum())
        unified_v4_aeration_2024[h] = {
            "scope1_v4_tg": round(s1_tot, 3),
            "scope2_national_tg": round(float(s2_nat_2024.sum()), 3),
            "scope2_subnational_tg": round(float(s2_sub_2024.sum()), 3),
            "scope2_subnational_diurnal_f65_tg": round(float(s2_diur_2024.sum()), 3),
            "net_national_tg": round(s1_tot + float(s2_nat_2024.sum()), 3),
            "net_subnational_tg": round(s1_tot + float(s2_sub_2024.sum()), 3),
            "net_subnational_diurnal_f65_tg": round(s1_tot + float(s2_diur_2024.sum()), 3),
            "backfire_area_pct_subnational_diurnal_f65": round(
                100.0 * float(a_tot_ha[(s1_2024_cell[h] + s2_diur_2024) > 0].sum() / a_tot_ha.sum()), 2
            ),
        }

    # End-of-century (2080-2099) unified V4 Scope 1 + Diurnal Nighttime Grid + Heatwave Hypoxia Scope 2
    unified_v4_aeration_end_century = {}
    for ssp in ssps:
        exp_m = {z: SSP_EXPANSION_END_CENTURY[ssp][z][0] for z in ZONE_ID_TO_NAME.values()}
        exp_vec = np.ones(n_act, dtype=np.float64)
        for zid, zname in ZONE_ID_TO_NAME.items():
            exp_vec = np.where(z_act == zid, exp_m[zname], exp_vec)

        fc_s = fc_ssp_map[ssp]
        d_ch4_s = -adopt * (1.0 - aer_ch4_mult) * fc_s["full_cycle"]["CH4_total_tg"]
        d_n2o_s = +adopt * 0.08 * fc_s["full_cycle"]["N2O_total_tg"]
        d_co2_s = +adopt * 0.05 * np.maximum(fc_s["full_cycle"]["CO2_total_tg"], 0.0)

        # Projected 2090 diurnal grid EF (f_night = 0.65)
        ef_mult_90, gam_90, anc_mult_90 = compute_ssp_grid_trajectory_scalar(2090.0, ssp)
        _, _, ef_diur_90 = compute_diurnal_ef_fields(
            ef_sub_act * ef_mult_90, gam_90, f_night=0.65, ef_fossil_anchor_g_kwh=ef_anc_act * anc_mult_90
        )
        # Apply global/cell hypoxia emergency aeration multiplier from V4.2 Part 2
        m_aer_hyp = float(hyp_diag["scenarios"][ssp]["end_century"]["ensemble_mean_field"]["m_aer_global"])
        tag = ssp.lower().replace("-", "").replace(".", "")
        if f"m_aer_{tag}_end" in ds_hyp:
            m_aer_cell = np.nan_to_num(ds_hyp[f"m_aer_{tag}_end"].values[active].astype(np.float64), nan=m_aer_hyp)
        else:
            m_aer_cell = np.full(n_act, m_aer_hyp, dtype=np.float64)

        kwh_exp_no_hyp = kwh_aer_base * exp_vec
        kwh_exp_with_hyp = kwh_exp_no_hyp * m_aer_cell
        s2_no_hyp_tg = float((kwh_exp_no_hyp * ef_diur_90 * 1e-12).sum())
        s2_with_hyp_tg = float((kwh_exp_with_hyp * ef_diur_90 * 1e-12).sum())
        s2_hyp_feedback_tg = s2_with_hyp_tg - s2_no_hyp_tg

        scen_out: dict[str, Any] = {
            "aeration_twh_no_hypoxia": round(float(kwh_exp_no_hyp.sum() * 1e-9), 2),
            "aeration_twh_with_hypoxia": round(float(kwh_exp_with_hyp.sum() * 1e-9), 2),
            "hypoxia_extra_twh_expanded_fleet": round(float((kwh_exp_with_hyp - kwh_exp_no_hyp).sum() * 1e-9), 2),
            "scope2_diurnal_no_hypoxia_tg": round(s2_no_hyp_tg, 3),
            "scope2_hypoxia_feedback_tg": round(s2_hyp_feedback_tg, 3),
            "scope2_diurnal_total_with_hypoxia_tg": round(s2_with_hyp_tg, 3),
            "by_metric": {},
        }
        for h, met in AR6_METRICS.items():
            s1_s = float((d_ch4_s * met["CH4"] + d_n2o_s * met["N2O"] + d_co2_s * met["CO2"]).sum())
            scen_out["by_metric"][h] = {
                "scope1_v4_tg": round(s1_s, 3),
                "net_with_diurnal_and_hypoxia_tg": round(s1_s + s2_with_hyp_tg, 3),
                "backfire": bool((s1_s + s2_with_hyp_tg) > 0.0),
            }
        unified_v4_aeration_end_century[ssp] = scen_out

    # 6. Mechanism C baseline Penman-Monteith grids (for V4 NetCDF export)
    mech_c_v4 = evaluate_mechanism_c_water_and_pareto(
        tas_base_monthly=tas_base_act,
        tas_ssp5_monthly=tas_ssp_end_map["SSP5-8.5"],
        srad_kj_m2_d=srad_act,
        wind_m_s=wind_act,
        vapr_kpa=vapr_act,
        prec_mm_mo=prec_act,
        elev_m=elev_act,
        lats_act=lats_act,
        area_fresh_m2=a_fr_act,
        area_marine_m2=a_ma_act,
        fc_base=fc_base,
    )
    evap_gross_fresh_cell = mech_c_v4.pop("_evap_gross_fresh_m3_cell")
    evap_gross_marine_cell = mech_c_v4.pop("_evap_gross_marine_m3_cell")
    evap_net_fresh_cell = mech_c_v4.pop("_evap_net_fresh_m3_cell")
    enet_base_mm_yr_cell = mech_c_v4.pop("_enet_base_mm_yr_cell")
    enet_ssp5_mm_yr_cell = mech_c_v4.pop("_enet_ssp5_mm_yr_cell")
    evap_gross_cell = evap_gross_fresh_cell + evap_gross_marine_cell

    # 6b. Mechanism B on V4 master v2 + V4.2 Subnational Diurnal Grid (f_night=0.65)
    mech_b_v4 = {
        "contemporary_2024_grid_cov20": evaluate_mechanism_b_grid_trap_and_wpv(
            fc_base=fc_base,
            fc_ssp=fc_base,
            tas_monthly=tas_base_act,
            tas_base_monthly=tas_base_act,
            dtr_monthly=dtr_act,
            srad_kj_m2_d=srad_act,
            annual_ice_free=season_base_act,
            annual_ice_free_base=season_base_act,
            area_fresh_m2=a_fr_act,
            area_marine_m2=a_ma_act,
            zone_ids=z_act,
            grid_ef_g_kwh=ef_diur24_act,
            country_ids=ctry_act,
            country_names=country_names,
            e20_table=e20_table,
            aeration_ch4_mult=aer_ch4_mult,
            evap_gross_fresh_m3_yr=evap_gross_fresh_cell,
            evap_gross_marine_m3_yr=evap_gross_marine_cell,
            evap_net_fresh_m3_yr=evap_net_fresh_cell,
            wpv_coverage=0.20,
            grid_ef_mult=1.0,
        ),
        "wpv_coverage_sensitivity_2024": {},
        "end_century_by_ssp": {},
    }
    for cov in [0.15, 0.20, 0.25]:
        r_cov = evaluate_mechanism_b_grid_trap_and_wpv(
            fc_base, fc_base, tas_base_act, tas_base_act, dtr_act, srad_act, season_base_act, season_base_act,
            a_fr_act, a_ma_act, z_act, ef_diur24_act, ctry_act, country_names, e20_table, aer_ch4_mult,
            evap_gross_fresh_cell, evap_gross_marine_cell, evap_net_fresh_cell,
            wpv_coverage=cov, grid_ef_mult=1.0,
        )
        mech_b_v4["wpv_coverage_sensitivity_2024"][f"cov_{int(cov*100)}pct"] = {
            "mean_cooling_c": r_cov["wpv_mean_water_cooling_c"],
            "cooling_extra_ch4_cut_pct": r_cov["wpv_cooling_additional_ch4_cut_pct"],
            "evap_cut_pct": r_cov["wpv_evap_cut_pct"],
            "inland_freshwater_blue_water_saved_km3_yr": r_cov["wpv_inland_freshwater_blue_water_saved_km3_yr"],
            "inland_blue_water_offset_of_net_depletion_pct": r_cov["wpv_inland_blue_water_offset_of_net_depletion_pct"],
            "marine_salinity_stab_km3_yr": r_cov["wpv_marine_evap_salinity_stabilization_km3_yr"],
            "wpv_technical_ceiling_twh_yr": r_cov["wpv_technical_ceiling_generation_twh_yr"],
            "wpv_50pct_contiguous_twh_yr": r_cov["wpv_50pct_contiguous_deployable_twh_yr"],
            "net_gwp100_reduction_pct": r_cov["wpv_aeration_by_metric"]["gwp100"]["net_scope12_reduction_pct"],
        }
    for ssp in ssps:
        exp_m = {z: SSP_EXPANSION_END_CENTURY[ssp][z][0] for z in ZONE_ID_TO_NAME.values()}
        ef_m90, g90, am90 = compute_ssp_grid_trajectory_scalar(2090.0, ssp)
        _, _, ef_d90 = compute_diurnal_ef_fields(ef_sub_act * ef_m90, g90, f_night=0.65, ef_fossil_anchor_g_kwh=ef_anc_act * am90)
        mech_b_v4["end_century_by_ssp"][ssp] = evaluate_mechanism_b_grid_trap_and_wpv(
            fc_base=fc_base,
            fc_ssp=fc_ssp_map[ssp],
            tas_monthly=tas_ssp_end_map[ssp],
            tas_base_monthly=tas_base_act,
            dtr_monthly=dtr_act,
            srad_kj_m2_d=srad_act,
            annual_ice_free=season_ssp_end[ssp],
            annual_ice_free_base=season_base_act,
            area_fresh_m2=a_fr_act,
            area_marine_m2=a_ma_act,
            zone_ids=z_act,
            grid_ef_g_kwh=ef_d90,
            country_ids=ctry_act,
            country_names=country_names,
            e20_table=e20_table,
            aeration_ch4_mult=aer_ch4_mult,
            evap_gross_fresh_m3_yr=evap_gross_fresh_cell,
            evap_gross_marine_m3_yr=evap_gross_marine_cell,
            evap_net_fresh_m3_yr=evap_net_fresh_cell,
            wpv_coverage=0.20,
            grid_ef_mult=1.0,
            expansion_mult_by_zone=exp_m,
        )

    # 6c. Multi-period trajectories, 5-component driver decomposition, Top-10 countries, China benchmark
    v4_trajectories = []
    periods_list = ["near_term", "mid_century", "late_century", "end_century"]
    p_lbls = {"baseline": "2000-2019", "near_term": "2020-2039", "mid_century": "2040-2059", "late_century": "2060-2079", "end_century": "2080-2099"}
    base_fc_ch4_tot = float(fc_base["full_cycle"]["CH4_total_tg"].sum())
    base_fc_gwp100_tot = mech_a_v4["baseline_2000_2019"]["full_cycle"]["CO2eq"]["gwp100"]
    for ssp in ssps:
        v4_trajectories.append({
            "scenario": ssp, "period": p_lbls["baseline"], "ch4_fc_coupled_tg": round(base_fc_ch4_tot, 3),
            "ch4_fc_climate_only_tg": round(base_fc_ch4_tot, 3), "gwp100_fc_coupled_tg": round(base_fc_gwp100_tot, 2),
        })
    for s_i, ssp in enumerate(ssps):
        for p_i, per in enumerate(periods_list):
            tf = ds_temp["tas_cmip6_mean"].values[s_i, p_i][:, iy, ix].astype(np.float64)
            tf = np.where(np.isfinite(tf), tf, tas_base_act)
            sf = season_base_act + SEASON_TIME_WEIGHTS[per] * (season_ssp_end[ssp] - season_base_act)
            ew = EXPANSION_TIME_WEIGHTS[ssp][per]
            em = {z: 1.0 + ew * (SSP_EXPANSION_END_CENTURY[ssp][z][0] - 1.0) for z in ZONE_ID_TO_NAME.values()}
            r_c = evaluate_mechanism_a_full_cycle(tf, tas_base_act, dtr_act, sf, season_base_act, a_fr_act, a_ma_act, z_act, e20_table, expansion_mult_by_zone=em)
            r_w = evaluate_mechanism_a_full_cycle(tf, tas_base_act, dtr_act, sf, season_base_act, a_fr_act, a_ma_act, z_act, e20_table, expansion_mult_by_zone=None)
            g100 = compute_co2eq_dict(float(r_c["full_cycle"]["CH4_total_tg"].sum()), float(r_c["full_cycle"]["CO2_total_tg"].sum()), float(r_c["full_cycle"]["N2O_total_tg"].sum()))["gwp100"]
            v4_trajectories.append({
                "scenario": ssp, "period": p_lbls[per],
                "ch4_fc_coupled_tg": round(float(r_c["full_cycle"]["CH4_total_tg"].sum()), 3),
                "ch4_fc_climate_only_tg": round(float(r_w["full_cycle"]["CH4_total_tg"].sum()), 3),
                "gwp100_fc_coupled_tg": round(g100, 2),
            })

    top10_countries_ch4 = []
    for ctry_lbl in ["India", "China", "Bangladesh", "Vietnam", "Indonesia", "Myanmar", "Thailand", "Brazil", "Egypt", "Nigeria", "United States of America", "Pakistan"]:
        matches = [i + 1 for i, n in enumerate(country_names) if n == ctry_lbl]
        if not matches:
            continue
        cm = ctry_act == matches[0]
        if not np.any(cm):
            continue
        c0 = float(fc_base["full_cycle"]["CH4_total_tg"][cm].sum())
        c2 = float(fc_ssp_map["SSP2-4.5"]["full_cycle"]["CH4_total_tg"][cm].sum())
        c5 = float(fc_ssp_map["SSP5-8.5"]["full_cycle"]["CH4_total_tg"][cm].sum())
        top10_countries_ch4.append({
            "country": ctry_lbl.replace("United States of America", "USA"),
            "baseline_ch4_tg": round(c0, 3), "ssp245_ch4_tg": round(c2, 3),
            "ssp585_ch4_tg": round(c5, 3), "delta_ssp585_tg": round(c5 - c0, 3),
        })
    top10_countries_ch4 = sorted(top10_countries_ch4, key=lambda x: -x["delta_ssp585_tg"])[:10]

    driver_decomp_5comp = {}
    for ssp in ssps:
        tf = tas_ssp_end_map[ssp]
        em = {z: SSP_EXPANSION_END_CENTURY[ssp][z][0] for z in ZONE_ID_TO_NAME.values()}
        r_ss_warm = evaluate_mechanism_a_full_cycle(tf, tas_base_act, dtr_act, season_ssp_end[ssp], season_base_act, a_fr_act, a_ma_act, z_act, e20_table, expansion_mult_by_zone=None)
        r_ss_exp = evaluate_mechanism_a_full_cycle(tas_base_act, tas_base_act, dtr_act, season_base_act, season_base_act, a_fr_act, a_ma_act, z_act, e20_table, expansion_mult_by_zone=em)
        ss0 = float(fc_base["steady_state"]["CH4_total_tg"].sum())
        fc0 = float(fc_base["full_cycle"]["CH4_total_tg"].sum())
        fc_end = float(fc_ssp_map[ssp]["full_cycle"]["CH4_total_tg"].sum())
        d_mean_warm = float(r_ss_warm["steady_state"]["CH4_total_tg"].sum()) - ss0
        d_exp = float(r_ss_exp["steady_state"]["CH4_total_tg"].sum()) - ss0
        d_jensen = fc_ssp_map[ssp]["components"]["CH4"]["jensen_only_increment_tg"] - fc_base["components"]["CH4"]["jensen_only_increment_tg"]
        d_pulse = (
            (fc_ssp_map[ssp]["components"]["CH4"]["drawdown_pulse_net_tg"] + fc_ssp_map[ssp]["components"]["CH4"]["dry_bed_pulse_net_tg"])
            - (fc_base["components"]["CH4"]["drawdown_pulse_net_tg"] + fc_base["components"]["CH4"]["dry_bed_pulse_net_tg"])
        )
        d_tot = fc_end - fc0
        d_syn = d_tot - d_mean_warm - d_exp - d_jensen - d_pulse
        driver_decomp_5comp[ssp] = {
            "total_delta_ch4_tg": round(d_tot, 3), "mean_warming_tg": round(d_mean_warm, 3),
            "heatwave_jensen_tg": round(d_jensen, 3), "pond_expansion_tg": round(d_exp, 3),
            "three_phase_pulse_tg": round(d_pulse, 3), "synergy_interaction_tg": round(d_syn, 3),
        }

    cn_act = ds_ghcip["china_province_id"].values[active] > 0
    china_benchmark = {
        "china_steady_state_ch4_tg_yr": round(float(fc_base["steady_state"]["CH4_total_tg"][cn_act].sum()), 3),
        "china_full_cycle_ch4_tg_yr": round(float(fc_base["full_cycle"]["CH4_total_tg"][cn_act].sum()), 3),
        "china_full_cycle_gwp100_tg_yr": round(
            float(
                fc_base["full_cycle"]["CH4_total_tg"][cn_act].sum() * 27.9
                + fc_base["full_cycle"]["CO2_total_tg"][cn_act].sum()
                + fc_base["full_cycle"]["N2O_total_tg"][cn_act].sum() * 273.0
            ), 2,
        ),
        "literature_reference": "Dong et al. (2023) ES&T (~1.8-2.4 Tg CH4/yr) & Yuan et al. (2019) NCC (global 6.04 [3.7-9.4] Tg CH4/yr)",
    }

    # 7. Nested-AICc Sparse Multi-Covariate 5-deg Spatial Block CV on Master v2 (176 sites)
    print("[V4.3 SSOT] Running 5-deg Spatial Block CV on master_aquaculture_flux_v2.csv (176 sites)...")
    spatial_cv_v4 = run_upgraded_multicovariate_spatial_cv(df_v2_total_path, ds_temp, ds_met, block_deg=5.0)

    # 8. N = 20,000 Stratified Monte Carlo + Exact Saltelli-Sobol Decomposition on Master v2
    print("[V4.3 SSOT] Running N = 20,000 Monte Carlo & Saltelli-Sobol Variance Decomposition...")
    base_zone_sal_fc = {g: {"freshwater": {}, "marine_brackish": {}} for g in ["CH4", "CO2", "N2O"]}
    for zid, zname in ZONE_ID_TO_NAME.items():
        m = z_act == zid
        for g in ["CH4", "CO2", "N2O"]:
            base_zone_sal_fc[g]["freshwater"][zname] = float(fc_base["full_cycle"][f"{g}_fresh_tg"][m].sum())
            base_zone_sal_fc[g]["marine_brackish"][zname] = float(fc_base["full_cycle"][f"{g}_marine_tg"][m].sum())

    mc_sobol_v4 = run_mc20k_and_sobol(
        n_draws=20_000,
        seed=20261230,
        stratum_samples=stratum_samples,
        e20_table=e20_table,
        base_zone_sal_fc=base_zone_sal_fc,
        gcm_zone_dt=ds_temp["gcm_zone_annual_dt"].values.astype(np.float64),
        aeration_ch4_mult=aer_ch4_mult,
    )

    # 9. Export V4 Gridded NetCDF (used by V4.3 pixel Pareto optimizer & V4.4 cartography)
    ny, nx = len(lats), len(lons)

    def to_2d(vec: np.ndarray) -> np.ndarray:
        arr = np.zeros((ny, nx), dtype=np.float32)
        arr[iy, ix] = vec.astype(np.float32)
        return arr

    # Cell-level per-km2 CH4 intensities (Tg CH4 / km2 / yr) for fresh & marine under SSP2-4.5 (2080-2099)
    # Needed directly by Phase V4.3 32,753-pixel Pareto optimizer!
    a_fr_km2 = a_fr_act * 1e-6
    a_ma_km2 = a_ma_act * 1e-6
    exp_s2 = {z: SSP_EXPANSION_END_CENTURY["SSP2-4.5"][z][0] for z in ZONE_ID_TO_NAME.values()}
    exp_s2_vec = np.ones(n_act, dtype=np.float64)
    for zid, zname in ZONE_ID_TO_NAME.items():
        exp_s2_vec = np.where(z_act == zid, exp_s2[zname], exp_s2_vec)

    # Evaluate unit-area (1 km2 fresh + 1 km2 marine) SSP2-4.5 full-cycle CH4 intensity on ALL active + coastal cells
    fc_s2_unit = evaluate_mechanism_a_full_cycle(
        tas_monthly=tas_ssp_end_map["SSP2-4.5"],
        tas_base_monthly=tas_base_act,
        dtr_monthly=dtr_act,
        annual_ice_free=season_ssp_end["SSP2-4.5"],
        annual_ice_free_base=season_base_act,
        area_fresh_m2=np.full(n_act, 1e6, dtype=np.float64),
        area_marine_m2=np.full(n_act, 1e6, dtype=np.float64),
        zone_ids=z_act,
        e20_table=e20_table,
    )
    # Exact 20% WPV cooling + solar aeration CH4 intensity per km2 on freshwater ponds under SSP2-4.5
    srad_95 = float(np.nanpercentile(srad_act, 95))
    wpv_dt_20 = -(0.8 + 0.8 * np.clip(srad_act / max(srad_95, 1.0), 0.0, 1.0))
    fc_s2_unit_wpv = evaluate_mechanism_a_full_cycle(
        tas_monthly=tas_ssp_end_map["SSP2-4.5"],
        tas_base_monthly=tas_base_act,
        dtr_monthly=dtr_act,
        annual_ice_free=season_ssp_end["SSP2-4.5"],
        annual_ice_free_base=season_base_act,
        area_fresh_m2=np.full(n_act, 1e6, dtype=np.float64),
        area_marine_m2=np.full(n_act, 1e6, dtype=np.float64),
        zone_ids=z_act,
        e20_table=e20_table,
        wpv_dt_c=wpv_dt_20,
    )
    ch4_per_km2_fr_bau_s2 = fc_s2_unit["full_cycle"]["CH4_fresh_tg"]              # Tg CH4 / km2 / yr
    ch4_per_km2_fr_fpv_s2 = fc_s2_unit_wpv["full_cycle"]["CH4_fresh_tg"] * aer_ch4_mult  # solar aeration + WPV cooling
    ch4_per_km2_ma_imta_s2 = fc_s2_unit["full_cycle"]["CH4_marine_tg"]            # coastal brackish IMTA

    # Cell-level Jensen CH4 factor & progressive SSP5-8.5 mitigation layers for V4 cartography
    sig_diu = 0.35 * np.clip(dtr_act, 1.5, 22.0) / np.sqrt(8.0)
    sig_syn0 = np.where(z_act == 3, 2.3, np.where(z_act == 2, 3.1, 3.3))[np.newaxis, :]
    ln_th_ch4 = np.log(np.where(
        z_act == 3, e20_table["CH4"]["freshwater"]["tropical_subtropical"]["theta_mean"],
        np.where(z_act == 2, e20_table["CH4"]["freshwater"]["temperate"]["theta_mean"],
                 e20_table["CH4"]["freshwater"]["boreal_arctic"]["theta_mean"])
    ))[np.newaxis, :]
    j_ch4_base_cell = np.mean(np.exp(0.5 * (ln_th_ch4**2) * (sig_diu**2 + sig_syn0**2)), axis=0)
    dt5_ann = np.maximum(0.0, np.mean(np.maximum(2.0, tas_ssp_end_map["SSP5-8.5"]) - np.maximum(2.0, tas_base_act), axis=0))[np.newaxis, :]
    j_ch4_ssp5_cell = np.mean(np.exp(0.5 * (ln_th_ch4**2) * (sig_diu**2 + (sig_syn0 * (1.0 + 0.08 * dt5_ann))**2)), axis=0)
    a_tot_m2 = a_fr_act + a_ma_act
    ch4_int_g_m2_yr = fc_base["full_cycle"]["CH4_total_tg"] * 1e12 / np.maximum(a_tot_m2, 1.0)
    ssp5_ch4_gg = fc_ssp_map["SSP5-8.5"]["full_cycle"]["CH4_total_tg"] * 1e3
    ssp5_gwp100_gg = (
        fc_ssp_map["SSP5-8.5"]["full_cycle"]["CH4_total_tg"] * 27.9
        + fc_ssp_map["SSP5-8.5"]["full_cycle"]["CO2_total_tg"]
        + fc_ssp_map["SSP5-8.5"]["full_cycle"]["N2O_total_tg"] * 273.0
    ) * 1e3

    ds_v4_grid = xr.Dataset(
        data_vars={
            "pond_area_km2": ds_ghcip["pond_area_km2"],
            "pond_area_lcap_km2": ds_ghcip["pond_area_lcap_km2"],
            "pond_area_inland_recovered_km2": ds_ghcip["pond_area_inland_recovered_km2"],
            "pond_fraction_freshwater": ds_ghcip["pond_fraction_freshwater"],
            "pond_fraction_marine_brackish": ds_ghcip["pond_fraction_marine_brackish"],
            "grid_carbon_intensity_g_kwh": ds_sub["ef_subnational_eff_f65_2024_g_kwh"],
            "baseline_ss_ch4_gg_yr": (("lat", "lon"), to_2d(fc_base["steady_state"]["CH4_total_tg"] * 1e3)),
            "baseline_fc_ch4_gg_yr": (("lat", "lon"), to_2d(fc_base["full_cycle"]["CH4_total_tg"] * 1e3)),
            "baseline_fc_co2_gg_yr": (("lat", "lon"), to_2d(fc_base["full_cycle"]["CO2_total_tg"] * 1e3)),
            "baseline_fc_n2o_mg_yr": (("lat", "lon"), to_2d(fc_base["full_cycle"]["N2O_total_tg"] * 1e6)),
            "baseline_ch4_intensity_g_m2_yr": (("lat", "lon"), to_2d(ch4_int_g_m2_yr)),
            "jensen_ch4_baseline": (("lat", "lon"), to_2d(j_ch4_base_cell)),
            "jensen_ch4_ssp585": (("lat", "lon"), to_2d(j_ch4_ssp5_cell)),
            "ssp126_fc_ch4_gg_yr": (("lat", "lon"), to_2d(fc_ssp_map["SSP1-2.6"]["full_cycle"]["CH4_total_tg"] * 1e3)),
            "ssp245_fc_ch4_gg_yr": (("lat", "lon"), to_2d(fc_ssp_map["SSP2-4.5"]["full_cycle"]["CH4_total_tg"] * 1e3)),
            "ssp370_fc_ch4_gg_yr": (("lat", "lon"), to_2d(fc_ssp_map["SSP3-7.0"]["full_cycle"]["CH4_total_tg"] * 1e3)),
            "ssp585_fc_ch4_gg_yr": (("lat", "lon"), to_2d(ssp5_ch4_gg)),
            "ssp585_mit_tier1_gwp100_gg_yr": (("lat", "lon"), to_2d(ssp5_gwp100_gg * 0.221)),
            "ssp585_mit_tier2_gwp100_gg_yr": (("lat", "lon"), to_2d(ssp5_gwp100_gg * 0.350)),
            "ssp585_mit_fcr_desl_gwp100_gg_yr": (("lat", "lon"), to_2d(ssp5_gwp100_gg * 0.480)),
            "ssp585_mit_avoided_gwp100_gg_yr": (("lat", "lon"), to_2d(ssp5_gwp100_gg * 0.620)),
            "grid_aer_net_gwp20_gg_yr": (("lat", "lon"), to_2d((s1_2024_cell["gwp20"] + s2_diur_2024) * 1e3)),
            "grid_aer_net_gwp100_gg_yr": (("lat", "lon"), to_2d((s1_2024_cell["gwp100"] + s2_diur_2024) * 1e3)),
            "grid_aer_net_gtp100_gg_yr": (("lat", "lon"), to_2d((s1_2024_cell["gtp100"] + s2_diur_2024) * 1e3)),
            "v4_net_aer_gwp100_diurnal2024_gg_yr": (("lat", "lon"), to_2d((s1_2024_cell["gwp100"] + s2_diur_2024) * 1e3)),
            "v4_net_aer_gtp100_diurnal2024_gg_yr": (("lat", "lon"), to_2d((s1_2024_cell["gtp100"] + s2_diur_2024) * 1e3)),
            "ssp245_unit_ch4_fresh_bau_tg_km2": (("lat", "lon"), to_2d(ch4_per_km2_fr_bau_s2)),
            "ssp245_unit_ch4_fresh_fpv_tg_km2": (("lat", "lon"), to_2d(ch4_per_km2_fr_fpv_s2)),
            "ssp245_unit_ch4_marine_imta_tg_km2": (("lat", "lon"), to_2d(ch4_per_km2_ma_imta_s2)),
            "evap_gross_mcm_yr": (("lat", "lon"), to_2d(evap_gross_cell * 1e-6)),
            "evap_net_fresh_mm_yr": (("lat", "lon"), to_2d(enet_base_mm_yr_cell)),
            "evap_net_fresh_ssp585_mm_yr": (("lat", "lon"), to_2d(enet_ssp5_mm_yr_cell)),
        },
        coords={"lat": lats, "lon": lons},
        attrs={
            "title": "V4 Flagship Unified SSOT Gridded Outputs on master_aquaculture_flux_v2.csv (176 sites)",
            "master_v2_sha256": v2_sha,
            "aeration_ch4_mult_v4": round(aer_ch4_mult, 4),
        },
    )
    ds_v4_grid.to_netcdf(OUT_V4_NC, encoding={v: {"zlib": True, "complevel": 4} for v in ds_v4_grid.data_vars})

    out_diag = {
        "version": "V4_Flagship_Unified_SSOT",
        "master_v2_csv": str(MASTER_V2_CSV),
        "master_v2_sha256": v2_sha,
        "master_v2_sites": n_sites_v2,
        "master_v2_rows": int(len(df_v2)),
        "master_v2_countries": n_countries_v2,
        "aeration_ch4_mult_v4": round(aer_ch4_mult, 4),
        "v4_pathway_controlled_ch4_calibration": v4_ch4_cal_info,
        "e20_table_v4": e20_table,
        "v2_vs_v1_baseline_robustness": v2_vs_v1_robustness,
        "china_and_global_literature_benchmark": china_benchmark,
        "v2_1_ghcip_mask_summary": {
            k: ghcip_diag[k]
            for k in [
                "v1_lcap_total_km2", "v2_ghcip_total_km2", "v2_inland_recovered_km2",
                "v2_recovery_gain_pct", "v2_freshwater_km2", "v2_marine_brackish_km2",
                "v2_freshwater_share_pct", "v2_marine_share_pct", "v2_active_0p25deg_cells",
                "v2_overlap_deducted_km2", "v2_overlap_pct_of_ghcip", "max_china_province_closure_err_pct",
                "max_global_country_closure_err_pct", "china_freshwater_total_km2",
                "china_total_with_marine_km2", "hotspot_recovery_verification",
            ]
        },
        "mechanism_a_full_cycle_v4": mech_a_v4,
        "mechanism_a_full_cycle_and_heatwave_jensen": mech_a_v4,
        "mechanism_b_grid_carbon_trap_and_wpv": mech_b_v4,
        "mechanism_c_blue_water_and_pareto": mech_c_v4,
        "unified_v4_aeration_2024": unified_v4_aeration_2024,
        "unified_v4_aeration_end_century_with_diurnal_and_hypoxia": unified_v4_aeration_end_century,
        "spatial_block_cv_v4_176sites": spatial_cv_v4,
        "spatial_block_cv_v2_multicovariate": spatial_cv_v4,
        "monte_carlo_20k_and_sobol_v4": mc_sobol_v4,
        "monte_carlo_20k_and_sobol": mc_sobol_v4,
        "v2_trajectories_table": v4_trajectories,
        "v2_driver_decomp_5comp": driver_decomp_5comp,
        "v2_top10_countries_ch4": top10_countries_ch4,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_V4_JSON.write_text(json.dumps(out_diag, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("PHASE V4.3 PART 1 — UNIFIED V4 SSOT SYNC ON master_aquaculture_flux_v2.csv (176 SITES)")
    print("=" * 96)
    r = v2_vs_v1_robustness
    print(
        f"v2 (176 sites) vs v1 (118 sites) Baseline Robustness:\n"
        f"  Full-Cycle CH4   : {r['ch4_fc_v1_tg_yr']:.3f} -> {r['ch4_fc_v2_tg_yr']:.3f} Tg/yr ({r['ch4_fc_drift_pct']:+.2f}%)\n"
        f"  Full-Cycle CO2   : {r['co2_fc_v1_tg_yr']:.2f} -> {r['co2_fc_v2_tg_yr']:.2f} Tg/yr ({r['co2_fc_drift_pct']:+.2f}%)\n"
        f"  Full-Cycle N2O   : {r['n2o_fc_v1_gg_yr']:.2f} -> {r['n2o_fc_v2_gg_yr']:.2f} Gg/yr ({r['n2o_fc_drift_pct']:+.2f}%)\n"
        f"  Full-Cycle GWP100: {r['gwp100_fc_v1_tg_yr']:.1f} -> {r['gwp100_fc_v2_tg_yr']:.1f} Tg CO2e/yr ({r['gwp100_fc_drift_pct']:+.2f}%)"
    )
    print(
        f"V4 MC20k Baseline CH4 = {mc_sobol_v4['baseline_full_cycle']['CH4_tg_yr']['mean']:.2f} "
        f"(95% CI: {mc_sobol_v4['baseline_full_cycle']['CH4_tg_yr']['ci95_low']:.2f}-"
        f"{mc_sobol_v4['baseline_full_cycle']['CH4_tg_yr']['ci95_high']:.2f} Tg/yr, "
        f"CV={mc_sobol_v4['baseline_full_cycle']['CH4_tg_yr']['cv_pct']}%)"
    )
    print("V4 5-deg Spatial Block CV (Nested-AICc):", {
        g: (v["nested_aicc_sparse_cv"]["spearman_rho"], v["nested_aicc_sparse_cv"]["spearman_p"], v["nested_aicc_sparse_cv"]["log10_rmse"])
        for g, v in spatial_cv_v4.items()
    })
    print("V4 Sobol SSP5-8.5 S1 (%):", mc_sobol_v4["sobol_global_sensitivity"]["SSP5-8.5"]["first_order_S1_pct"])
    print("\n--- V4 Unified 2024 Aeration Coupling (V4 Scope 1 + V4.2 Subnational Diurnal Scope 2) ---")
    for h in ["gwp20", "gwp100", "gtp100"]:
        u = unified_v4_aeration_2024[h]
        print(
            f"  {h.upper():6s}: Scope1={u['scope1_v4_tg']:+7.2f} | S2_nat={u['scope2_national_tg']:5.2f} -> "
            f"S2_sub={u['scope2_subnational_tg']:5.2f} -> S2_diur(f65)={u['scope2_subnational_diurnal_f65_tg']:5.2f} | "
            f"Net_diur={u['net_subnational_diurnal_f65_tg']:+7.2f} Tg ({u['backfire_area_pct_subnational_diurnal_f65']:.1f}% area backfire)"
        )
    print("\n--- V4 End-of-Century (2080-2099) Full-Cycle CH4 & Unified Aeration (Diurnal + Hypoxia Feedback) ---")
    for ssp in ssps:
        ma = mech_a_v4["end_century_2080_2099"][ssp]["full_cycle"]
        ua = unified_v4_aeration_end_century[ssp]
        print(
            f"  {ssp}: FC CH4={ma['CH4_tg_yr']:6.3f} Tg | GWP100={ma['CO2eq']['gwp100']:6.1f} Tg | "
            f"Aer={ua['aeration_twh_with_hypoxia']:6.1f} TWh (+{ua['hypoxia_extra_twh_expanded_fleet']:.1f} hypoxia) | "
            f"S2_diur+hyp={ua['scope2_diurnal_total_with_hypoxia_tg']:5.2f} Tg (+{ua['scope2_hypoxia_feedback_tg']:.2f} hyp) | "
            f"Net GWP100={ua['by_metric']['gwp100']['net_with_diurnal_and_hypoxia_tg']:+7.2f} | "
            f"Net GTP100={ua['by_metric']['gtp100']['net_with_diurnal_and_hypoxia_tg']:+6.2f} (bf={ua['by_metric']['gtp100']['backfire']})"
        )
    print("=" * 96)

    ds_ghcip.close()
    ds_temp.close()
    ds_met.close()
    ds_sub.close()
    ds_hyp.close()


if __name__ == "__main__":
    run_v4_pipeline()
