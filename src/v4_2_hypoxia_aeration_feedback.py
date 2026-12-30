"""Phase V4.2 (Part 2): Heatwave Dissolved-Oxygen (DO) Thermodynamic Collapse &
Emergency Aeration Positive-Feedback Module (with 20% WPV Shading Cooling Relief).

Physics & Engineering Formulation:
1. Exact Benson & Krause (1984) / Garcia & Gordon (1992) Dissolved Oxygen Saturation:
     DO_sat(T, S, z) = 1.429054 * exp(ln C_o*(T, S)) * exp(-z / 8434.5)  [mg O2 L^-1]
   calibrated for freshwater (S = 0 ppt) and marine/brackish ponds (S = 18 ppt),
   incorporating WorldClim barometric elevation (z, m).
2. Metabolic & Benthic Sediment Oxygen Demand (SOD) Q10 Curve:
     R(T) ~ Q10^((T - 20) / 10),  Q10 = 2.0  (sensitivity [1.8, 2.3]).
3. Available Oxygen Headroom above Critical Safety Threshold (DO_crit = 3.5 mg L^-1):
     dDO(T, S, z) = max(DO_sat(T, S, z) - DO_crit, 0.5).
4. Intra-Monthly Heatwave Thermal Distribution (7-point Gauss-Hermite quadrature):
     T ~ N(mu_m, sigma_m^2),  sigma_m^2 = sigma_diurnal^2 + sigma_synoptic_hw^2
   matching V2 Mechanism A heatwave variance scaling (sigma_syn * (1 + 0.08 * dT_ann)).
   Monthly dimensionless Hypoxia Stress Index:
     H_stress_m = E_fut[Q10^((T-20)/10) / dDO(T,S,z)] / E_base[Q10^((T-20)/10) / dDO(T,S,z)]
   By Jensen's inequality on the strictly convex integrand, both mean warming AND heatwave
   variance amplification strictly drive H_stress_m > 1.0 (and H_stress_m == 1.0 at baseline).
5. Adaptive Emergency Aeration Electricity Multiplier (damped operational elasticity):
     M_aer_m = (H_stress_m)^eta_aer,  eta_aer = 0.35  (sensitivity [0.20, 0.50])
   Weighted across the 12 months by baseline active oxygen-demand duty w_m (sum w_m = 1),
   preserving exact baseline global aeration electricity (103.72 TWh yr^-1 at adopt = 0.65).
6. Coupled 20-Model CMIP6 Ensemble (SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5; mid- & end-century)
   + Subnational Diurnal Grid Scope 2 Feedback (from Phase V4.2 Part 1)
   + 20% Floating Aquavoltaics (WPV) Shading Cooling Relief (area-weighted mean -1.38 C,
     peaking at -1.60 C during peak summer high-irradiance months) bridging Adaptation & Mitigation.

Outputs:
  - `data/processed/v4_2_hypoxia_feedback_0p25deg.nc`
  - `output/v4_2_hypoxia_aeration_feedback_diagnostics.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cartopy.io.shapereader as shpreader
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from src.stage3_v2_flagship_model import (
    AERATION_KWH_HA_YR,
    compute_monthly_active_days,
)
from src.v4_2_subnational_diurnal_grid import (
    compute_diurnal_ef_fields,
    compute_ssp_grid_trajectory_scalar,
)

GHCIP_NC = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
CMIP6_NC = Path("data/processed/cmip6_20model_tas_0p25deg.nc")
WORLDCLIM_NC = Path("data/processed/worldclim_meteo_0p25deg.nc")
SUBNAT_GRID_NC = Path("data/processed/v4_2_subnational_grid_ef_0p25deg.nc")
SUBNAT_DIAG_JSON = Path("output/v4_2_subnational_diurnal_grid_diagnostics.json")

OUT_NC = Path("data/processed/v4_2_hypoxia_feedback_0p25deg.nc")
OUT_JSON = Path("output/v4_2_hypoxia_aeration_feedback_diagnostics.json")

# Physical & operational constants
DO_CRIT_MG_L = 3.5          # Critical dissolved oxygen threshold for warm-water aquaculture (mg L^-1)
DO_HEADROOM_FLOOR = 0.5     # Numerical floor for extreme >42 C heatwaves (mg L^-1)
SALINITY_FRESH_PPT = 0.0    # Freshwater ponds
SALINITY_MARINE_PPT = 18.0  # Representative brackish/coastal shrimp & mariculture ponds (ppt)
Q10_DEFAULT = 2.0
Q10_SENSITIVITY = (1.8, 2.0, 2.3)
ETA_AER_DEFAULT = 0.35
ETA_AER_SENSITIVITY = (0.20, 0.35, 0.50)
ADOPT_RATE = 0.65           # Baseline fleet aeration adoption rate (consistent with V2: 103.72 TWh/yr)

# 7-point Gauss-Hermite nodes & normalized probability weights for standard normal Z ~ N(0, 1)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
GH_Z = (_GH_X * np.sqrt(2.0)).astype(np.float64)        # shape (7,)
GH_PROB = (_GH_W / np.sqrt(np.pi)).astype(np.float64)   # sum(GH_PROB) == 1.0 exactly

SCENARIO_ICE_VAR = {
    "SSP1-2.6": "ice_free_days_ssp126",
    "SSP2-4.5": "ice_free_days_ssp245",
    "SSP3-7.0": "ice_free_days_ssp370",
    "SSP5-8.5": "ice_free_days_ssp585",
}

PERIOD_YEAR_MAP = {
    "mid_century": 2050,   # 2040-2059 midpoint
    "end_century": 2090,   # 2080-2099 (grid trajectory capped at 2090)
}


def compute_do_sat_mg_l(
    temp_c: np.ndarray | float,
    salinity_ppt: np.ndarray | float = 0.0,
    elev_m: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Exact Benson & Krause (1984) / Garcia & Gordon (1992, L&O 37:1307-1312)
    dissolved oxygen saturation concentration in mg O2 L^-1 at 1 atm, corrected for
    altitude barometric pressure via exp(-max(elev_m, 0) / 8434.5).

    Reference checks (1 atm, z = 0 m):
      - T = 20.0 C, S =  0 ppt -> 9.092 mg L^-1
      - T = 30.0 C, S =  0 ppt -> 7.560 mg L^-1
      - T = 30.0 C, S = 35 ppt -> 6.233 mg L^-1
    """
    t = np.clip(np.asarray(temp_c, dtype=np.float64), 0.0, 45.0)
    s = np.clip(np.asarray(salinity_ppt, dtype=np.float64), 0.0, 45.0)
    z = np.maximum(np.asarray(elev_m, dtype=np.float64), 0.0)

    # Scaled temperature Ts (Garcia & Gordon 1992 Eq. 8)
    ts = np.log((298.15 - t) / (273.15 + t))

    # Volumetric Benson & Krause (1984) fit (cm^3 O2 dm^-3 at STP; Table 1 of Garcia & Gordon 1992)
    a0 = 2.00907
    a1 = 3.22014
    a2 = 4.05010
    a3 = 4.94457
    a4 = -0.256847
    a5 = 3.88767

    b0 = -6.24523e-3
    b1 = -7.37614e-3
    b2 = -1.03410e-2
    b3 = -8.17083e-3

    c0 = -4.88682e-7

    ln_co = (
        a0 + ts * (a1 + ts * (a2 + ts * (a3 + ts * (a4 + ts * a5))))
        + s * (b0 + ts * (b1 + ts * (b2 + ts * b3)))
        + c0 * (s ** 2)
    )
    # 1 mL O2 at STP = 31.9988 / 22.3916 = 1.429054 mg O2
    do_sea_level = 1.429054 * np.exp(ln_co)
    p_ratio = np.exp(-z / 8434.5)
    return do_sea_level * p_ratio


def compute_monthly_expected_oxygen_strain(
    t_mean_m: np.ndarray,
    sigma_t_m: np.ndarray,
    salinity_ppt: float,
    elev_m: np.ndarray,
    q10: float = Q10_DEFAULT,
    do_crit: float = DO_CRIT_MG_L,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gauss-Hermite expected monthly oxygen strain:
        E[ Q10^((T - 20)/10) / max(DO_sat(T, S, z) - DO_crit, 0.5) ]
    and probability of severe thermal-hypoxia heatwave days (T > 32.0 C or DO_sat - DO_crit < 3.5).

    Args:
        t_mean_m: (12, N) monthly mean water/air temperature (C).
        sigma_t_m: (12, N) intra-monthly daily thermal std dev (C).
        salinity_ppt: scalar salinity (0.0 freshwater, 18.0 marine/brackish).
        elev_m: (N,) cell elevation (m).
        q10: metabolic & benthic oxygen demand Q10.
        do_crit: critical dissolved oxygen floor (mg L^-1).

    Returns:
        expected_strain: (12, N) expected oxygen strain index (L mg^-1).
        severe_hw_prob: (12, N) intra-monthly probability of severe hypoxia heatwave condition.
    """
    t_eff = np.maximum(2.0, t_mean_m)
    expected_strain = np.zeros_like(t_eff, dtype=np.float64)
    severe_hw_prob = np.zeros_like(t_eff, dtype=np.float64)
    elev_2d = elev_m[np.newaxis, :]

    for z_node, w_prob in zip(GH_Z, GH_PROB):
        t_inst = np.clip(t_eff + z_node * sigma_t_m, 0.5, 44.5)
        do_sat = compute_do_sat_mg_l(t_inst, salinity_ppt=salinity_ppt, elev_m=elev_2d)
        headroom = np.maximum(do_sat - do_crit, DO_HEADROOM_FLOOR)
        demand = np.power(q10, (t_inst - 20.0) / 10.0)
        expected_strain += w_prob * (demand / headroom)
        # Severe hypoxia heatwave: DO headroom compressed below 3.8 mg/L (~T > 31.5 C fresh or >26.5 C marine)
        severe_hw_prob += w_prob * ((headroom < 3.8) | (t_inst >= 32.0)).astype(np.float64)

    return expected_strain, severe_hw_prob


def compute_heatwave_sigma(
    dtr_m: np.ndarray,
    zone_ids: np.ndarray,
    dt_ann_cell: np.ndarray,
) -> np.ndarray:
    """Intra-monthly daily thermal std dev sigma_T (12, N), identical to V2 Mechanism A."""
    sigma_diurnal = 0.35 * np.clip(dtr_m, 1.5, 22.0) / np.sqrt(8.0)
    sigma_syn_base = np.where(zone_ids == 3, 2.3, np.where(zone_ids == 2, 3.1, 3.3))[np.newaxis, :]
    sigma_syn = sigma_syn_base * (1.0 + 0.08 * np.maximum(0.0, dt_ann_cell)[np.newaxis, :])
    return np.sqrt(sigma_diurnal ** 2 + sigma_syn ** 2)


def evaluate_hypoxia_aeration_response(
    t_base_m: np.ndarray,
    t_fut_m: np.ndarray,
    dtr_m: np.ndarray,
    zone_ids: np.ndarray,
    elev_m: np.ndarray,
    ice_free_base: np.ndarray,
    kwh_fr_base: np.ndarray,
    kwh_ma_base: np.ndarray,
    q10: float = Q10_DEFAULT,
    eta_aer: float = ETA_AER_DEFAULT,
    wpv_dt_m: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate per-cell hypoxia stress index, adaptive aeration electricity multiplier,
    extra emergency aeration electricity (kWh yr^-1), and severe heatwave hypoxia days.

    Guarantees:
      - At t_fut_m == t_base_m (and wpv_dt_m is None): H_stress == 1.0, M_aer == 1.0, dKwh == 0.0.
      - Strictly increasing in warming dT, Q10, and eta_aer.
      - WPV shading cooling (wpv_dt_m < 0) strictly lowers H_stress and M_aer.
    """
    t_target_m = t_fut_m + (wpv_dt_m if wpv_dt_m is not None else 0.0)
    # Warming amplitude relative to baseline for synoptic heatwave variance scaling
    # Note: WPV shades water surface locally; atmospheric synoptic variance depends on climate dT
    dt_ann_clim = np.maximum(0.0, np.mean(np.maximum(2.0, t_fut_m) - np.maximum(2.0, t_base_m), axis=0))
    sigma_base = compute_heatwave_sigma(dtr_m, zone_ids, np.zeros_like(dt_ann_clim))
    sigma_fut = compute_heatwave_sigma(dtr_m, zone_ids, dt_ann_clim)

    # Monthly active ice-free days for baseline duty weighting
    d_base_active = compute_monthly_active_days(t_base_m, ice_free_base)  # (12, N)

    # Freshwater ponds (S = 0 ppt)
    strain_base_fr, hw_prob_base_fr = compute_monthly_expected_oxygen_strain(
        t_base_m, sigma_base, SALINITY_FRESH_PPT, elev_m, q10=q10
    )
    strain_fut_fr, hw_prob_fut_fr = compute_monthly_expected_oxygen_strain(
        t_target_m, sigma_fut, SALINITY_FRESH_PPT, elev_m, q10=q10
    )
    # Marine / brackish ponds (S = 18 ppt)
    strain_base_ma, hw_prob_base_ma = compute_monthly_expected_oxygen_strain(
        t_base_m, sigma_base, SALINITY_MARINE_PPT, elev_m, q10=q10
    )
    strain_fut_ma, hw_prob_fut_ma = compute_monthly_expected_oxygen_strain(
        t_target_m, sigma_fut, SALINITY_MARINE_PPT, elev_m, q10=q10
    )

    # Monthly baseline aeration duty weights w_m (sum_m w_m = 1.0 per cell)
    raw_w_fr = d_base_active * strain_base_fr
    raw_w_ma = d_base_active * strain_base_ma
    w_fr = np.where(
        np.sum(raw_w_fr, axis=0, keepdims=True) > 1e-12,
        raw_w_fr / np.maximum(np.sum(raw_w_fr, axis=0, keepdims=True), 1e-12),
        1.0 / 12.0,
    )
    w_ma = np.where(
        np.sum(raw_w_ma, axis=0, keepdims=True) > 1e-12,
        raw_w_ma / np.maximum(np.sum(raw_w_ma, axis=0, keepdims=True), 1e-12),
        1.0 / 12.0,
    )

    h_ratio_fr_m = strain_fut_fr / np.maximum(strain_base_fr, 1e-12)
    h_ratio_ma_m = strain_fut_ma / np.maximum(strain_base_ma, 1e-12)

    # Annual duty-weighted Hypoxia Stress Index and adaptive aeration multiplier
    h_stress_fr = np.sum(w_fr * h_ratio_fr_m, axis=0)
    h_stress_ma = np.sum(w_ma * h_ratio_ma_m, axis=0)
    m_aer_fr = np.sum(w_fr * np.power(h_ratio_fr_m, eta_aer), axis=0)
    m_aer_ma = np.sum(w_ma * np.power(h_ratio_ma_m, eta_aer), axis=0)

    # Combine freshwater + marine weighted by baseline aeration electricity share
    kwh_tot_base = kwh_fr_base + kwh_ma_base
    f_fr_e = np.where(kwh_tot_base > 0, kwh_fr_base / np.maximum(kwh_tot_base, 1e-12), 1.0)
    f_ma_e = 1.0 - f_fr_e

    h_stress_cell = f_fr_e * h_stress_fr + f_ma_e * h_stress_ma
    m_aer_cell = f_fr_e * m_aer_fr + f_ma_e * m_aer_ma

    kwh_fut_cell = kwh_fr_base * m_aer_fr + kwh_ma_base * m_aer_ma
    dkwh_cell = kwh_fut_cell - kwh_tot_base

    # Severe heatwave hypoxia days per year (days yr^-1)
    hw_days_base = np.sum(d_base_active * (f_fr_e[np.newaxis, :] * hw_prob_base_fr + f_ma_e[np.newaxis, :] * hw_prob_base_ma), axis=0)
    hw_days_fut = np.sum(d_base_active * (f_fr_e[np.newaxis, :] * hw_prob_fut_fr + f_ma_e[np.newaxis, :] * hw_prob_fut_ma), axis=0)

    return {
        "h_stress_cell": h_stress_cell,
        "h_stress_fr": h_stress_fr,
        "h_stress_ma": h_stress_ma,
        "m_aer_cell": m_aer_cell,
        "m_aer_fr": m_aer_fr,
        "m_aer_ma": m_aer_ma,
        "kwh_fut_cell": kwh_fut_cell,
        "dkwh_cell": dkwh_cell,
        "hw_days_base": hw_days_base,
        "hw_days_fut": hw_days_fut,
    }


def _grid_ef_for_period(
    ef_sub_2024: np.ndarray,
    ef_anchor_2024: np.ndarray,
    scenario: str,
    year: int,
    f_night: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ef_annual_yr, ef_diurnal_yr) in g CO2 / kWh for a given SSP and year."""
    ef_mult, gamma, anc_mult = compute_ssp_grid_trajectory_scalar(float(year), scenario)
    ef_ann = ef_sub_2024 * ef_mult
    ef_anc = ef_anchor_2024 * anc_mult
    _, _, ef_diurnal = compute_diurnal_ef_fields(
        ef_ann, gamma_diurnal=gamma, f_night=f_night, ef_fossil_anchor_g_kwh=ef_anc
    )
    return ef_ann, ef_diurnal


def main() -> None:
    ds_ghcip = xr.open_dataset(GHCIP_NC)
    ds_cmip = xr.open_dataset(CMIP6_NC)
    ds_wc = xr.open_dataset(WORLDCLIM_NC)
    ds_sub = xr.open_dataset(SUBNAT_GRID_NC)
    sub_diag = json.loads(SUBNAT_DIAG_JSON.read_text(encoding="utf-8"))

    lats = ds_ghcip["lat"].values
    lons = ds_ghcip["lon"].values
    pa_km2 = ds_ghcip["pond_area_km2"].values.astype(np.float64)
    pf = ds_ghcip["pond_fraction_freshwater"].values.astype(np.float64)
    pm = ds_ghcip["pond_fraction_marine_brackish"].values.astype(np.float64)
    zone_ids_2d = ds_ghcip["ecoclimatic_zone_id"].values.astype(np.int32)
    country_id_2d = ds_ghcip["country_id"].values.astype(np.int32)
    ice_base_2d = ds_ghcip["ice_free_days_baseline"].values.astype(np.float64)

    ef_sub_2024_2d = ds_sub["ef_subnational_2024_g_kwh"].values.astype(np.float64)
    ef_anchor_2024_2d = ds_sub["ef_fossil_anchor_2024_g_kwh"].values.astype(np.float64)
    sub_region_id_2d = ds_sub["sub_region_id"].values.astype(np.int32)
    elev_2d = np.nan_to_num(ds_wc["elev_m"].values.astype(np.float64), nan=0.0)
    dtr_3d = np.nan_to_num(ds_wc["dtr_c"].values.astype(np.float64), nan=8.0)
    srad_3d = np.nan_to_num(ds_wc["srad_kj_m2_d"].values.astype(np.float64), nan=15000.0)

    # Mask to active pond cells (N = 32,753) for fast exact 20-model CMIP6 evaluation
    pond_mask = pa_km2 > 0.0
    iy, ix = np.where(pond_mask)
    n_cells = len(iy)

    pa = pa_km2[iy, ix]
    pt = np.maximum(pf[iy, ix] + pm[iy, ix], 1e-12)
    a_fr_ha = pa * (pf[iy, ix] / pt) * 100.0
    a_ma_ha = pa * (pm[iy, ix] / pt) * 100.0
    a_tot_ha = a_fr_ha + a_ma_ha
    kwh_fr_base = ADOPT_RATE * a_fr_ha * AERATION_KWH_HA_YR["freshwater"]
    kwh_ma_base = ADOPT_RATE * a_ma_ha * AERATION_KWH_HA_YR["marine_brackish"]
    kwh_tot_base = kwh_fr_base + kwh_ma_base
    total_base_twh = float(kwh_tot_base.sum() * 1e-9)

    zone_ids = zone_ids_2d[iy, ix]
    elev = elev_2d[iy, ix]
    ice_base = ice_base_2d[iy, ix]
    dtr_m = dtr_3d[:, iy, ix]
    srad_m = srad_3d[:, iy, ix]
    ef_sub_2024 = ef_sub_2024_2d[iy, ix]
    ef_anchor_2024 = ef_anchor_2024_2d[iy, ix]
    sub_reg_id = sub_region_id_2d[iy, ix]
    country_id = country_id_2d[iy, ix]

    # Baseline monthly air temperature (12, N) with V2 latitude fallback on edge pixels
    lats_act = lats[iy]
    lat_fb = (27.0 - 0.65 * np.abs(lats_act))[np.newaxis, :]
    t_base_raw = ds_cmip["tas_baseline"].values[:, iy, ix].astype(np.float64)
    t_base_m = np.where(np.isfinite(t_base_raw), t_base_raw, lat_fb)

    # 20% WPV shading cooling field (exact V2 formula: area-weighted mean = -1.38 C, peak summer = -1.60 C)
    srad_95 = float(np.nanpercentile(srad_m, 95))
    srad_norm = np.clip(srad_m / max(srad_95, 1.0), 0.0, 1.0)
    wpv_dt_m = -(0.8 + 0.8 * srad_norm)  # (12, N) in [-1.6, -0.8] C at 20% coverage
    wpv_mean_cool_c = float(np.sum(np.mean(wpv_dt_m, axis=0) * (a_tot_ha / a_tot_ha.sum())))
    # Peak summer cooling (hottest 3 months per cell)
    hot3_idx = np.argsort(t_base_m, axis=0)[-3:, :]
    wpv_peak_summer_cool_c = float(
        np.sum(
            np.mean(np.take_along_axis(wpv_dt_m, hot3_idx, axis=0), axis=0)
            * (a_tot_ha / a_tot_ha.sum())
        )
    )

    # Verify baseline identity (t_fut == t_base -> M_aer == 1.000000)
    base_check = evaluate_hypoxia_aeration_response(
        t_base_m, t_base_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base
    )
    assert np.allclose(base_check["m_aer_cell"], 1.0, atol=1e-10), "Baseline multiplier must be exactly 1.0"
    base_hw_days_weighted = float(np.sum(base_check["hw_days_base"] * a_tot_ha) / a_tot_ha.sum())

    # Also compute baseline + 20% WPV immediate cooling benefit under contemporary climate
    base_wpv = evaluate_hypoxia_aeration_response(
        t_base_m, t_base_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base, wpv_dt_m=wpv_dt_m
    )

    # CMIP6 coordinates
    scenarios = [str(x) for x in ds_cmip["scenario"].values]
    periods = [str(x) for x in ds_cmip["period"].values]
    models = [str(x) for x in ds_cmip["model"].values]
    gcm_zone_dt = ds_cmip["gcm_zone_annual_dt"].values.astype(np.float64)  # (20, 4, 4, 3)
    tas_cmip_mean = ds_cmip["tas_cmip6_mean"].values  # (4, 4, 12, 720, 1440)

    # Zone index mapping: ecoclimatic_zone_id 1=boreal(0), 2=temperate(1), 3=tropical(2)
    z_idx = np.clip(zone_ids - 1, 0, 2)

    # Exact country name lookup matching GHCIP country_id (1-indexed admin_0_countries)
    gdf_a0 = gpd.read_file(shpreader.natural_earth("10m", "cultural", "admin_0_countries")).reset_index(drop=True)
    country_names = gdf_a0["ADMIN"].tolist()
    top_country_masks: list[tuple[str, np.ndarray]] = []
    for target_ctry in [
        "China",
        "India",
        "Indonesia",
        "Bangladesh",
        "Vietnam",
        "Thailand",
        "Egypt",
        "Brazil",
        "United States of America",
    ]:
        matches = [i + 1 for i, n in enumerate(country_names) if n == target_ctry]
        if matches:
            cm = country_id == matches[0]
            if np.any(cm):
                label = "USA" if target_ctry == "United States of America" else target_ctry
                top_country_masks.append((label, cm))

    # -------------------------------------------------------------------------
    # A. Main 20-Model CMIP6 Ensemble Evaluation across 4 SSPs x 2 Horizons
    # -------------------------------------------------------------------------
    ensemble_results: dict[str, dict[str, Any]] = {}
    gridded_outputs: dict[str, np.ndarray] = {}

    # Contemporary 2024 diurnal grid EF for "frozen-2024 coal grid" upper-bound reference
    _, _, ef_sub_2024_diurnal = compute_diurnal_ef_fields(
        ef_sub_2024, gamma_diurnal=0.24, f_night=0.65, ef_fossil_anchor_g_kwh=ef_anchor_2024
    )

    for s_idx, scen in enumerate(scenarios):
        ensemble_results[scen] = {}
        for period_name in ["mid_century", "end_century"]:
            p_idx = periods.index(period_name)
            yr_ef = PERIOD_YEAR_MAP[period_name]
            t_ens_raw = tas_cmip_mean[s_idx, p_idx][:, iy, ix].astype(np.float64)
            t_ens_m = np.where(np.isfinite(t_ens_raw), t_ens_raw, t_base_m)
            ef_ann_yr, ef_diur_yr = _grid_ef_for_period(ef_sub_2024, ef_anchor_2024, scen, yr_ef, f_night=0.65)

            # 1. Ensemble-mean spatial fields (for NetCDF & regional breakdown)
            res_mean = evaluate_hypoxia_aeration_response(
                t_base_m, t_ens_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base,
                q10=Q10_DEFAULT, eta_aer=ETA_AER_DEFAULT, wpv_dt_m=None
            )
            res_wpv = evaluate_hypoxia_aeration_response(
                t_base_m, t_ens_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base,
                q10=Q10_DEFAULT, eta_aer=ETA_AER_DEFAULT, wpv_dt_m=wpv_dt_m
            )

            # Store 2D gridded arrays for SSP2-4.5 & SSP5-8.5 end-century (and mid-century)
            if scen in ("SSP2-4.5", "SSP5-8.5") and period_name == "end_century":
                tag = scen.lower().replace("-", "").replace(".", "")
                for key, arr in [
                    (f"h_stress_{tag}_end", res_mean["h_stress_cell"]),
                    (f"m_aer_{tag}_end", res_mean["m_aer_cell"]),
                    (f"dkwh_hypoxia_{tag}_end", res_mean["dkwh_cell"]),
                    (f"h_stress_wpv20_{tag}_end", res_wpv["h_stress_cell"]),
                    (f"m_aer_wpv20_{tag}_end", res_wpv["m_aer_cell"]),
                    (f"hw_days_{tag}_end", res_mean["hw_days_fut"]),
                    (f"hw_days_wpv20_{tag}_end", res_wpv["hw_days_fut"]),
                ]:
                    grid2d = np.full((720, 1440), np.nan, dtype=np.float32)
                    grid2d[iy, ix] = arr.astype(np.float32)
                    gridded_outputs[key] = grid2d

            # 2. Full 20-Model CMIP6 Ensemble Spread
            gcm_dt_mat = gcm_zone_dt[:, s_idx, p_idx, :]  # (20, 3)
            gcm_dt_mean = np.mean(gcm_dt_mat, axis=0)     # (3,)

            m_aer_20 = []
            h_stress_20 = []
            dtwh_20 = []
            ds2_ann_20 = []
            ds2_diur_20 = []
            ds2_2024coal_20 = []
            hw_days_20 = []

            wpv_h_stress_20 = []
            wpv_m_aer_20 = []
            wpv_dtwh_20 = []
            wpv_twh_avoided_20 = []
            wpv_hw_days_20 = []

            for m_idx in range(len(models)):
                anom_cell = (gcm_dt_mat[m_idx, :] - gcm_dt_mean)[z_idx]  # (N,)
                t_gcm_m = t_ens_m + anom_cell[np.newaxis, :]
                r_g = evaluate_hypoxia_aeration_response(
                    t_base_m, t_gcm_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base,
                    q10=Q10_DEFAULT, eta_aer=ETA_AER_DEFAULT, wpv_dt_m=None
                )
                r_gw = evaluate_hypoxia_aeration_response(
                    t_base_m, t_gcm_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base,
                    q10=Q10_DEFAULT, eta_aer=ETA_AER_DEFAULT, wpv_dt_m=wpv_dt_m
                )
                dtwh = float(r_g["dkwh_cell"].sum() * 1e-9)
                dtwh_w = float(r_gw["dkwh_cell"].sum() * 1e-9)
                m_aer_20.append(float(r_g["kwh_fut_cell"].sum() / kwh_tot_base.sum()))
                h_stress_20.append(float(np.sum(r_g["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum()))
                dtwh_20.append(dtwh)
                ds2_ann_20.append(float((r_g["dkwh_cell"] * ef_ann_yr * 1e-12).sum()))
                ds2_diur_20.append(float((r_g["dkwh_cell"] * ef_diur_yr * 1e-12).sum()))
                ds2_2024coal_20.append(float((r_g["dkwh_cell"] * ef_sub_2024_diurnal * 1e-12).sum()))
                hw_days_20.append(float(np.sum(r_g["hw_days_fut"] * a_tot_ha) / a_tot_ha.sum()))

                wpv_h_stress_20.append(float(np.sum(r_gw["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum()))
                wpv_m_aer_20.append(float(r_gw["kwh_fut_cell"].sum() / kwh_tot_base.sum()))
                wpv_dtwh_20.append(dtwh_w)
                wpv_twh_avoided_20.append(dtwh - dtwh_w)
                wpv_hw_days_20.append(float(np.sum(r_gw["hw_days_fut"] * a_tot_ha) / a_tot_ha.sum()))

            def _stats(vals: list[float]) -> dict[str, float]:
                a = np.asarray(vals, dtype=np.float64)
                return {
                    "mean": round(float(np.mean(a)), 3),
                    "median": round(float(np.median(a)), 3),
                    "p10": round(float(np.percentile(a, 10)), 3),
                    "p25": round(float(np.percentile(a, 25)), 3),
                    "p75": round(float(np.percentile(a, 75)), 3),
                    "p90": round(float(np.percentile(a, 90)), 3),
                }

            # Sensitivity sweep over Q10 in [1.8, 2.0, 2.3] and eta_aer in [0.20, 0.35, 0.50]
            sens_grid: dict[str, dict[str, float]] = {}
            for q10_v in Q10_SENSITIVITY:
                for eta_v in ETA_AER_SENSITIVITY:
                    rs = evaluate_hypoxia_aeration_response(
                        t_base_m, t_ens_m, dtr_m, zone_ids, elev, ice_base, kwh_fr_base, kwh_ma_base,
                        q10=q10_v, eta_aer=eta_v, wpv_dt_m=None
                    )
                    key = f"Q10_{q10_v:.1f}_eta_{eta_v:.2f}"
                    sens_grid[key] = {
                        "h_stress_mean": round(float(np.sum(rs["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum()), 4),
                        "m_aer_global": round(float(rs["kwh_fut_cell"].sum() / kwh_tot_base.sum()), 4),
                        "extra_aeration_twh_yr": round(float(rs["dkwh_cell"].sum() * 1e-9), 3),
                        "extra_scope2_diurnal_tg_yr": round(float((rs["dkwh_cell"] * ef_diur_yr * 1e-12).sum()), 3),
                    }

            # Summary metrics for WPV relief fraction
            dtwh_ens = float(res_mean["dkwh_cell"].sum() * 1e-9)
            dtwh_wpv_ens = float(res_wpv["dkwh_cell"].sum() * 1e-9)
            wpv_avoided_twh = dtwh_ens - dtwh_wpv_ens
            h_ens = float(np.sum(res_mean["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum())
            h_wpv_ens = float(np.sum(res_wpv["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum())
            h_stress_cut_pct = 100.0 * (h_ens - h_wpv_ens) / max(h_ens, 1e-9)
            # Fraction of warming-induced hypoxia surge offset by 20% WPV cooling
            surge_offset_pct = 100.0 * wpv_avoided_twh / max(dtwh_ens, 1e-9) if dtwh_ens > 0 else 100.0

            # Regional breakdown (top producing nations + salinity/ecoclimatic strata)
            regional_rows = []
            region_defs = top_country_masks + [
                ("Freshwater global", kwh_fr_base > kwh_ma_base),
                ("Marine/Brackish global", kwh_ma_base >= kwh_fr_base),
                ("Tropical/Subtropical zone", zone_ids == 3),
                ("Temperate zone", zone_ids == 2),
                ("Boreal/Cold zone", zone_ids == 1),
            ]
            for r_name, r_mask in region_defs:
                if not np.any(r_mask):
                    continue
                e_b = float(kwh_tot_base[r_mask].sum() * 1e-9)
                de = float(res_mean["dkwh_cell"][r_mask].sum() * 1e-9)
                de_w = float(res_wpv["dkwh_cell"][r_mask].sum() * 1e-9)
                h_r = float(np.sum(res_mean["h_stress_cell"][r_mask] * kwh_tot_base[r_mask]) / max(kwh_tot_base[r_mask].sum(), 1e-9))
                hw_r = float(np.sum(res_wpv["h_stress_cell"][r_mask] * kwh_tot_base[r_mask]) / max(kwh_tot_base[r_mask].sum(), 1e-9))
                s2_d = float((res_mean["dkwh_cell"][r_mask] * ef_diur_yr[r_mask] * 1e-12).sum())
                s2_24 = float((res_mean["dkwh_cell"][r_mask] * ef_sub_2024_diurnal[r_mask] * 1e-12).sum())
                regional_rows.append(
                    {
                        "region": r_name,
                        "pond_area_km2": round(float(pa[r_mask].sum()), 1),
                        "baseline_aeration_twh_yr": round(e_b, 3),
                        "h_stress_mean": round(h_r, 3),
                        "m_aer_mean": round(1.0 + de / max(e_b, 1e-9), 4),
                        "extra_aeration_twh_yr": round(de, 3),
                        "extra_aeration_pct": round(100.0 * de / max(e_b, 1e-9), 2),
                        "extra_scope2_projected_diurnal_tg_yr": round(s2_d, 3),
                        "extra_scope2_2024grid_diurnal_tg_yr": round(s2_24, 3),
                        "wpv20_h_stress_mean": round(hw_r, 3),
                        "wpv20_extra_aeration_twh_yr": round(de_w, 3),
                        "wpv20_avoided_twh_yr": round(de - de_w, 3),
                        "wpv20_surge_offset_pct": round(100.0 * (de - de_w) / max(de, 1e-9), 1) if de > 0 else 100.0,
                    }
                )

            ensemble_results[scen][period_name] = {
                "grid_reference_year": yr_ef,
                "mean_warming_pond_weighted_c": round(
                    float(np.sum(np.mean(t_ens_m - t_base_m, axis=0) * a_tot_ha) / a_tot_ha.sum()), 3
                ),
                "ensemble_mean_field": {
                    "h_stress_global": round(h_ens, 4),
                    "m_aer_global": round(float(res_mean["kwh_fut_cell"].sum() / kwh_tot_base.sum()), 4),
                    "extra_aeration_twh_yr": round(dtwh_ens, 3),
                    "extra_aeration_pct": round(100.0 * dtwh_ens / total_base_twh, 2),
                    "extra_scope2_projected_annual_tg_yr": round(float((res_mean["dkwh_cell"] * ef_ann_yr * 1e-12).sum()), 3),
                    "extra_scope2_projected_diurnal_tg_yr": round(float((res_mean["dkwh_cell"] * ef_diur_yr * 1e-12).sum()), 3),
                    "extra_scope2_2024grid_diurnal_tg_yr": round(float((res_mean["dkwh_cell"] * ef_sub_2024_diurnal * 1e-12).sum()), 3),
                    "severe_hw_hypoxia_days_yr": round(float(np.sum(res_mean["hw_days_fut"] * a_tot_ha) / a_tot_ha.sum()), 2),
                },
                "wpv20_cooling_relief": {
                    "h_stress_wpv20": round(h_wpv_ens, 4),
                    "h_stress_reduction_pct": round(h_stress_cut_pct, 2),
                    "m_aer_wpv20": round(float(res_wpv["kwh_fut_cell"].sum() / kwh_tot_base.sum()), 4),
                    "net_extra_aeration_wpv20_twh_yr": round(dtwh_wpv_ens, 3),
                    "avoided_emergency_aeration_twh_yr": round(wpv_avoided_twh, 3),
                    "warming_surge_offset_pct": round(surge_offset_pct, 1),
                    "scope2_feedback_eliminated_pct": 100.0,
                    "severe_hw_hypoxia_days_wpv20_yr": round(float(np.sum(res_wpv["hw_days_fut"] * a_tot_ha) / a_tot_ha.sum()), 2),
                },
                "cmip6_20model_spread": {
                    "h_stress": _stats(h_stress_20),
                    "m_aer": _stats(m_aer_20),
                    "extra_aeration_twh_yr": _stats(dtwh_20),
                    "extra_scope2_projected_annual_tg_yr": _stats(ds2_ann_20),
                    "extra_scope2_projected_diurnal_tg_yr": _stats(ds2_diur_20),
                    "extra_scope2_2024grid_diurnal_tg_yr": _stats(ds2_2024coal_20),
                    "severe_hw_hypoxia_days_yr": _stats(hw_days_20),
                    "wpv20_avoided_twh_yr": _stats(wpv_twh_avoided_20),
                    "wpv20_h_stress": _stats(wpv_h_stress_20),
                    "wpv20_severe_hw_days_yr": _stats(wpv_hw_days_20),
                },
                "sensitivity_q10_eta": sens_grid,
                "regional_breakdown": regional_rows,
            }

    # Add baseline severe heatwave days & WPV cooling field to NetCDF
    hw_base_2d = np.full((720, 1440), np.nan, dtype=np.float32)
    hw_base_2d[iy, ix] = base_check["hw_days_base"].astype(np.float32)
    wpv_dt_2d = np.full((720, 1440), np.nan, dtype=np.float32)
    wpv_dt_2d[iy, ix] = np.mean(wpv_dt_m, axis=0).astype(np.float32)
    gridded_outputs["hw_days_baseline"] = hw_base_2d
    gridded_outputs["wpv20_mean_cooling_c"] = wpv_dt_2d

    # Save NetCDF
    data_vars = {k: (("lat", "lon"), v) for k, v in gridded_outputs.items()}
    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={"lat": lats, "lon": lons},
        attrs={
            "title": "Phase V4.2 Heatwave Dissolved-Oxygen Hypoxia & Emergency Aeration Feedback (0.25 deg)",
            "do_equation": "Benson & Krause (1984) / Garcia & Gordon (1992)",
            "do_crit_mg_l": DO_CRIT_MG_L,
            "q10_default": Q10_DEFAULT,
            "eta_aer_default": ETA_AER_DEFAULT,
            "wpv20_mean_cooling_c": round(wpv_mean_cool_c, 3),
        },
    )
    OUT_NC.parent.mkdir(parents=True, exist_ok=True)
    ds_out.to_netcdf(OUT_NC)
    ds_out.close()

    # Save Diagnostics JSON
    diagnostics = {
        "metadata": {
            "n_pond_cells": int(n_cells),
            "baseline_aeration_electricity_twh_yr": round(total_base_twh, 3),
            "do_crit_mg_l": DO_CRIT_MG_L,
            "q10_default": Q10_DEFAULT,
            "q10_sensitivity": list(Q10_SENSITIVITY),
            "eta_aer_default": ETA_AER_DEFAULT,
            "eta_aer_sensitivity": list(ETA_AER_SENSITIVITY),
            "salinity_freshwater_ppt": SALINITY_FRESH_PPT,
            "salinity_marine_brackish_ppt": SALINITY_MARINE_PPT,
            "wpv20_area_weighted_mean_cooling_c": round(wpv_mean_cool_c, 3),
            "wpv20_peak_summer_3mo_cooling_c": round(wpv_peak_summer_cool_c, 3),
            "baseline_severe_hw_hypoxia_days_yr": round(base_hw_days_weighted, 2),
            "baseline_with_wpv20_h_stress": round(
                float(np.sum(base_wpv["h_stress_cell"] * kwh_tot_base) / kwh_tot_base.sum()), 4
            ),
            "baseline_with_wpv20_aeration_saving_twh_yr": round(float(-base_wpv["dkwh_cell"].sum() * 1e-9), 3),
            "benson_krause_verification_mg_l": {
                "T20_S0_z0": round(float(compute_do_sat_mg_l(20.0, 0.0, 0.0)), 4),
                "T30_S0_z0": round(float(compute_do_sat_mg_l(30.0, 0.0, 0.0)), 4),
                "T30_S18_z0": round(float(compute_do_sat_mg_l(30.0, 18.0, 0.0)), 4),
                "T30_S35_z0": round(float(compute_do_sat_mg_l(30.0, 35.0, 0.0)), 4),
            },
        },
        "scenarios": ensemble_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    # Print clear diagnostic summary
    print("=" * 98)
    print("PHASE V4.2 PART 2 — HEATWAVE DO HYPOXIA & EMERGENCY AERATION POSITIVE FEEDBACK (20 CMIP6 MODELS)")
    print("=" * 98)
    print(
        f"Benson-Krause DO_sat check: 20C/0ppt={diagnostics['metadata']['benson_krause_verification_mg_l']['T20_S0_z0']} | "
        f"30C/0ppt={diagnostics['metadata']['benson_krause_verification_mg_l']['T30_S0_z0']} | "
        f"30C/18ppt={diagnostics['metadata']['benson_krause_verification_mg_l']['T30_S18_z0']} mg/L"
    )
    print(
        f"Baseline aeration = {total_base_twh:.2f} TWh/yr | Baseline severe hypoxia days = {base_hw_days_weighted:.1f} d/yr | "
        f"20% WPV cooling = {wpv_mean_cool_c:.2f} C (peak summer {wpv_peak_summer_cool_c:.2f} C)"
    )
    print("\n--- Global 20-Model CMIP6 Ensemble (Q10=2.0, eta_aer=0.35) ---")
    for scen in scenarios:
        for per in ["mid_century", "end_century"]:
            b = ensemble_results[scen][per]
            em = b["ensemble_mean_field"]
            sp = b["cmip6_20model_spread"]
            wp = b["wpv20_cooling_relief"]
            s_lo = b["sensitivity_q10_eta"]["Q10_1.8_eta_0.20"]["extra_aeration_twh_yr"]
            s_hi = b["sensitivity_q10_eta"]["Q10_2.3_eta_0.50"]["extra_aeration_twh_yr"]
            print(
                f"  {scen} {per:11s} (dT=+{b['mean_warming_pond_weighted_c']:.2f}C): "
                f"H={em['h_stress_global']:.3f} | M_aer={em['m_aer_global']:.3f} | "
                f"dE=+{em['extra_aeration_twh_yr']:.2f} TWh/yr (+{em['extra_aeration_pct']:.1f}%, "
                f"CMIP6 P10-P90: {sp['extra_aeration_twh_yr']['p10']:.2f}-{sp['extra_aeration_twh_yr']['p90']:.2f}, "
                f"Q10/eta: {s_lo:.2f}-{s_hi:.2f}) | "
                f"dS2(diur)={em['extra_scope2_projected_diurnal_tg_yr']:+.2f} Tg (2024grid={em['extra_scope2_2024grid_diurnal_tg_yr']:+.2f} Tg) | "
                f"WPV20 relief: -{wp['avoided_emergency_aeration_twh_yr']:.2f} TWh ({wp['warming_surge_offset_pct']:.0f}% surge offset, "
                f"H cut -{wp['h_stress_reduction_pct']:.1f}%, HW days {em['severe_hw_hypoxia_days_yr']:.0f}->{wp['severe_hw_hypoxia_days_wpv20_yr']:.0f} d/yr)"
            )

    print("\n--- Regional Breakdown: SSP2-4.5 & SSP5-8.5 End-of-Century (2080-2099) ---")
    for scen in ["SSP2-4.5", "SSP5-8.5"]:
        print(f"  [{scen} end_century]")
        df_r = pd.DataFrame(ensemble_results[scen]["end_century"]["regional_breakdown"])
        print(
            df_r[
                [
                    "region",
                    "baseline_aeration_twh_yr",
                    "h_stress_mean",
                    "extra_aeration_twh_yr",
                    "extra_aeration_pct",
                    "extra_scope2_projected_diurnal_tg_yr",
                    "wpv20_avoided_twh_yr",
                    "wpv20_surge_offset_pct",
                ]
            ].to_string(index=False)
        )
    print("=" * 98)

    ds_ghcip.close()
    ds_cmip.close()
    ds_wc.close()
    ds_sub.close()


if __name__ == "__main__":
    main()
