"""Verification test suite for Phase V4.1b (strict boundary merge & AOA) and
Phase V4.2 (subnational diurnal grid coal lock-in + heatwave DO hypoxia aeration feedback).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.v4_2_hypoxia_aeration_feedback import (
    compute_do_sat_mg_l,
    evaluate_hypoxia_aeration_response,
)
from src.v4_2_subnational_diurnal_grid import compute_diurnal_ef_fields

MASTER_V1 = Path("data/processed/master_aquaculture_flux.csv")
MASTER_V1_SHA = Path("data/processed/master_aquaculture_flux.sha256")
MASTER_V2 = Path("data/processed/master_aquaculture_flux_v2.csv")
MASTER_V2_SHA = Path("data/processed/master_aquaculture_flux_v2.sha256")
FARM_PONDS_CSV = Path("data/processed/supplementary_agricultural_farm_ponds.csv")
V4_1B_JSON = Path("output/v4_1b_master_merge_and_aoa_diagnostics.json")

SUBNAT_NC = Path("data/processed/v4_2_subnational_grid_ef_0p25deg.nc")
SUBNAT_JSON = Path("output/v4_2_subnational_diurnal_grid_diagnostics.json")
HYPOXIA_NC = Path("data/processed/v4_2_hypoxia_feedback_0p25deg.nc")
HYPOXIA_JSON = Path("output/v4_2_hypoxia_aeration_feedback_diagnostics.json")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Phase V4.1b Ecological Boundary & Checksum Lock Integrity
# ---------------------------------------------------------------------------


def test_v4_1b_master_locks_and_strict_boundary_separation() -> None:
    # V1 lock untouched
    expected_v1 = MASTER_V1_SHA.read_text(encoding="utf-8").strip().split()[0]
    assert _sha256_file(MASTER_V1) == expected_v1
    df_v1 = pd.read_csv(MASTER_V1)
    assert df_v1["site_row_id"].nunique() == 118

    # V2 lock valid & strictly aquaculture ponds
    expected_v2 = MASTER_V2_SHA.read_text(encoding="utf-8").strip().split()[0]
    assert _sha256_file(MASTER_V2) == expected_v2
    df_v2 = pd.read_csv(MASTER_V2)
    assert df_v2["site_row_id"].nunique() == 176
    assert "AQ_0188" not in set(df_v2["site_row_id"])
    assert "IND_THKp1" not in set(df_v2["site_row_id"])
    assert not df_v2["country"].isin(["Denmark", "Sweden", "Australia", "Canada"]).any()

    # Farm ponds archived strictly separately (188 sites, zero overlap)
    df_fp = pd.read_csv(FARM_PONDS_CSV)
    assert df_fp["site_id"].nunique() == 188
    assert set(df_fp["site_id"]).isdisjoint(set(df_v2["site_row_id"]))

    # Fixed-metric Meyer-Pebesma AOA coverage strictly improves globally & across newly added continents
    diag = json.loads(V4_1B_JSON.read_text(encoding="utf-8"))
    reg_jump = {r["region"]: r for r in diag["aoa_fixed_v1_metric_expansion"]["regional_jump"]}
    assert reg_jump["Global"]["v2_area_aoa_pct"] > reg_jump["Global"]["v1_area_aoa_pct"]
    assert reg_jump["Global"]["v2_ch4_aoa_pct"] > reg_jump["Global"]["v1_ch4_aoa_pct"]
    for cont in ("South Asia", "Latin America", "Africa", "Europe"):
        assert reg_jump[cont]["delta_area_aoa_pp"] > 0.0


# ---------------------------------------------------------------------------
# 2. Phase V4.2 Part 1: Diurnal Conservation, Monotonicity & Subnational Grid
# ---------------------------------------------------------------------------


def test_diurnal_grid_mass_conservation_and_monotonicity() -> None:
    ef_test = np.array([50.0, 140.4, 300.0, 550.0, 678.2, 895.0, 1000.0], dtype=np.float64)
    for gamma in (0.0, 0.14, 0.35, 0.55):
        ef_day, ef_night, ef_50 = compute_diurnal_ef_fields(ef_test, gamma_diurnal=gamma, f_night=0.50)
        # Exact energy/carbon conservation: 0.5*(EF_day + EF_night) == EF_ann
        assert np.allclose(0.5 * (ef_day + ef_night), ef_test, atol=1e-9)
        assert np.allclose(ef_50, ef_test, atol=1e-9)
        assert np.all(ef_day >= 0.0)
        assert np.all(ef_night >= ef_day - 1e-12)

    # Strict monotonicity in f_night on thermal grids when gamma > 0
    thermal = np.array([450.0, 600.0, 750.0], dtype=np.float64)
    _, _, e50 = compute_diurnal_ef_fields(thermal, gamma_diurnal=0.40, f_night=0.50)
    _, _, e55 = compute_diurnal_ef_fields(thermal, gamma_diurnal=0.40, f_night=0.55)
    _, _, e65 = compute_diurnal_ef_fields(thermal, gamma_diurnal=0.40, f_night=0.65)
    _, _, e75 = compute_diurnal_ef_fields(thermal, gamma_diurnal=0.40, f_night=0.75)
    assert np.all(e75 > e65) and np.all(e65 > e55) and np.all(e55 > e50)


def test_subnational_grid_outputs_and_trap_extension() -> None:
    ds = xr.open_dataset(SUBNAT_NC)
    assert ds["ef_subnational_2024_g_kwh"].shape == (720, 1440)
    assert ds["ef_national_2024_g_kwh"].shape == (720, 1440)
    assert ds["ef_fossil_anchor_2024_g_kwh"].shape == (720, 1440)
    # Conservation on gridded 2024 day/night fields
    ef_sub = ds["ef_subnational_2024_g_kwh"].values.astype(np.float64)
    ef_d = ds["ef_subnational_day_2024_g_kwh"].values.astype(np.float64)
    ef_n = ds["ef_subnational_night_2024_g_kwh"].values.astype(np.float64)
    assert np.allclose(0.5 * (ef_d + ef_n), ef_sub, atol=1e-3)
    # Official nighttime fossil anchors present (China 832.5, India OM 963.0, USA SRMV 554.0)
    anc = ds["ef_fossil_anchor_2024_g_kwh"].values
    assert np.any(np.isclose(anc, 832.5, atol=0.1))
    assert np.any(np.isclose(anc, 963.0, atol=0.1))
    assert np.any(np.isclose(anc, 554.0, atol=0.1))
    ds.close()

    diag = json.loads(SUBNAT_JSON.read_text(encoding="utf-8"))
    # Subnational + diurnal flips 2024 global net GWP100 to net backfire (> 0)
    gc = diag["global_contemporary_2024"]
    assert gc["scope2_subnational_diurnal_f65_tg"] > gc["scope2_subnational_annual_avg_tg"]
    assert gc["global_net_gwp100_subnational_diurnal_f65_tg"] > 0.0

    # India subnational shift > +4% due to Eastern coal corridor pond concentration
    assert diag["country_national_vs_subnational_2024"]["India"]["scope2_shift_pct"] > 4.0

    # Subnational hydro vs coal contrasts (MEE 2023 + CEA v22.0)
    by_reg = {r["subregion"]: r for r in diag["top_subnational_regions_2024"]}
    assert by_reg["Sichuan"]["ef_subnational_g_kwh"] == pytest.approx(140.4, abs=0.2)
    assert by_reg["Yunnan"]["ef_subnational_g_kwh"] == pytest.approx(107.3, abs=0.2)
    assert by_reg["Anhui"]["ef_subnational_g_kwh"] == pytest.approx(655.3, abs=0.2)
    assert by_reg["Jiangsu"]["ef_subnational_g_kwh"] == pytest.approx(582.7, abs=0.2)
    assert by_reg["Shandong"]["ef_subnational_g_kwh"] == pytest.approx(641.0, abs=0.2)
    assert by_reg["CEA_Eastern"]["ef_subnational_g_kwh"] > by_reg["CEA_Southern"]["ef_subnational_g_kwh"]

    # Every SSP shows positive peak nighttime penalty and strictly extended GWP100 trap exit
    for ssp, res in diag["diurnal_coal_lockin_2024_2090_by_ssp"].items():
        assert res["peak_nighttime_penalty_pct_f65"] > 10.0, f"{ssp} penalty too low"
        assert res["global_gwp100_trap_exit_year"]["extension_years_f65_vs_f50"] >= 10
        assert res["cumulative_extra_scope2_co2_2024_2090_tg_f65"] > 200.0


# ---------------------------------------------------------------------------
# 3. Phase V4.2 Part 2: Benson-Krause DO Thermodynamics & Hypoxia Feedback
# ---------------------------------------------------------------------------


def test_benson_krause_do_sat_reference_and_monotonicity() -> None:
    # Exact textbook Benson & Krause (1984) / Garcia & Gordon (1992) values
    assert float(compute_do_sat_mg_l(20.0, 0.0, 0.0)) == pytest.approx(9.092, abs=0.03)
    assert float(compute_do_sat_mg_l(30.0, 0.0, 0.0)) == pytest.approx(7.560, abs=0.03)
    assert float(compute_do_sat_mg_l(30.0, 35.0, 0.0)) == pytest.approx(6.233, abs=0.04)

    # Strictly decreasing in T, S, and altitude z
    temps = np.linspace(0.0, 40.0, 41)
    assert np.all(np.diff(compute_do_sat_mg_l(temps, 0.0, 0.0)) < 0.0)
    sals = np.linspace(0.0, 40.0, 41)
    assert np.all(np.diff(compute_do_sat_mg_l(25.0, sals, 0.0)) < 0.0)
    elevs = np.linspace(0.0, 4000.0, 41)
    assert np.all(np.diff(compute_do_sat_mg_l(25.0, 0.0, elevs)) < 0.0)


def test_hypoxia_aeration_monotonicity_and_wpv_cooling_relief() -> None:
    # Synthetic 3-cell test (tropical freshwater, tropical brackish, temperate freshwater)
    t_base = np.tile(np.array([[27.0, 28.0, 18.0]]), (12, 1))
    dtr = np.full((12, 3), 8.0)
    zones = np.array([3, 3, 2], dtype=np.int32)
    elev = np.array([10.0, 5.0, 100.0])
    ice_free = np.array([365.0, 365.0, 280.0])
    kwh_fr = np.array([1e6, 0.0, 1e6])
    kwh_ma = np.array([0.0, 2e6, 0.0])

    # 1. Exact baseline identity
    r0 = evaluate_hypoxia_aeration_response(t_base, t_base, dtr, zones, elev, ice_free, kwh_fr, kwh_ma)
    assert np.allclose(r0["h_stress_cell"], 1.0, atol=1e-10)
    assert np.allclose(r0["m_aer_cell"], 1.0, atol=1e-10)
    assert np.allclose(r0["dkwh_cell"], 0.0, atol=1e-6)

    # 2. Monotonicity in warming amplitude dT (+2 C vs +4 C)
    r2 = evaluate_hypoxia_aeration_response(t_base, t_base + 2.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma)
    r4 = evaluate_hypoxia_aeration_response(t_base, t_base + 4.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma)
    assert np.all(r4["h_stress_cell"] > r2["h_stress_cell"])
    assert np.all(r2["h_stress_cell"] > 1.0)
    assert np.all(r4["m_aer_cell"] > r2["m_aer_cell"])
    assert np.all(r2["m_aer_cell"] > 1.0)

    # 3. Monotonicity in Q10 (1.8 < 2.0 < 2.3)
    rq_lo = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, q10=1.8)
    rq_md = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, q10=2.0)
    rq_hi = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, q10=2.3)
    assert np.all(rq_hi["m_aer_cell"] > rq_md["m_aer_cell"])
    assert np.all(rq_md["m_aer_cell"] > rq_lo["m_aer_cell"])

    # 4. Monotonicity in eta_aer (0.20 < 0.35 < 0.50)
    re_lo = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, eta_aer=0.20)
    re_md = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, eta_aer=0.35)
    re_hi = evaluate_hypoxia_aeration_response(t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, eta_aer=0.50)
    assert np.all(re_hi["m_aer_cell"] > re_md["m_aer_cell"])
    assert np.all(re_md["m_aer_cell"] > re_lo["m_aer_cell"])

    # 5. WPV cooling (-1.4 C) strictly reduces hypoxia stress and emergency aeration demand
    r_wpv = evaluate_hypoxia_aeration_response(
        t_base, t_base + 3.0, dtr, zones, elev, ice_free, kwh_fr, kwh_ma, wpv_dt_m=np.full((12, 3), -1.4)
    )
    assert np.all(r_wpv["h_stress_cell"] < rq_md["h_stress_cell"])
    assert np.all(r_wpv["m_aer_cell"] < rq_md["m_aer_cell"])


def test_hypoxia_gridded_outputs_and_scenario_ordering() -> None:
    ds = xr.open_dataset(HYPOXIA_NC)
    for var in ("h_stress_ssp245_end", "m_aer_ssp245_end", "h_stress_ssp585_end", "m_aer_ssp585_end"):
        assert ds[var].shape == (720, 1440)
    ds.close()

    diag = json.loads(HYPOXIA_JSON.read_text(encoding="utf-8"))
    # WPV area-weighted cooling matches V2 benchmark (-1.38 C)
    assert diag["metadata"]["wpv20_area_weighted_mean_cooling_c"] == pytest.approx(-1.38, abs=0.05)

    s2_end = diag["scenarios"]["SSP2-4.5"]["end_century"]
    s5_end = diag["scenarios"]["SSP5-8.5"]["end_century"]
    assert s5_end["ensemble_mean_field"]["extra_aeration_twh_yr"] > s2_end["ensemble_mean_field"]["extra_aeration_twh_yr"] > 0.0
    assert s5_end["ensemble_mean_field"]["h_stress_global"] > s2_end["ensemble_mean_field"]["h_stress_global"] > 1.0
    # WPV 20% shading cuts emergency aeration demand substantially in both scenarios
    assert s2_end["wpv20_cooling_relief"]["warming_surge_offset_pct"] > 40.0
    assert s5_end["wpv20_cooling_relief"]["warming_surge_offset_pct"] > 20.0
    assert s5_end["wpv20_cooling_relief"]["severe_hw_hypoxia_days_wpv20_yr"] < s5_end["ensemble_mean_field"]["severe_hw_hypoxia_days_yr"]
