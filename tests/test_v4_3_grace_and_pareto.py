"""Verification test suite for Phase V4.3:
  1. Unified V4 Flagship SSOT sync on master_aquaculture_flux_v2.csv (176 sites)
  2. GRACE groundwater depletion funnels & dry-season pond blue-water coupling
  3. 32,753+ pixel-level HiGHS multi-objective Pareto optimization under strict hard redlines
     (exact +2.7300 Mt protein, 0.0 ha mangrove loss, 0.0 ha cropland loss in primary,
     0.0 km2 new freshwater ponds in GRACE depletion / high-BWS funnels, strict Pareto
     monotonicity & convexity, and dominance over 200 MC feasible suboptimal portfolios).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

MASTER_V2 = Path("data/processed/master_aquaculture_flux_v2.csv")
MASTER_V2_SHA = Path("data/processed/master_aquaculture_flux_v2.sha256")
V4_DIAG_JSON = Path("output/v4_flagship_diagnostics.json")
V4_GRID_NC = Path("output/v4_flagship_gridded_outputs.nc")

CONSTRAINTS_NC = Path("data/processed/v4_hydro_land_constraints_0p25deg.nc")
GRACE_BW_NC = Path("data/processed/v4_3_grace_bluewater_0p25deg.nc")
ALLOC_NC = Path("data/processed/v4_3_pixel_pareto_allocation_0p25deg.nc")
COMBINED_JSON = Path("output/v4_3_grace_and_pareto_diagnostics.json")


def test_v4_unified_ssot_master_v2_sync_and_robustness() -> None:
    expected_sha = MASTER_V2_SHA.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(MASTER_V2.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    d = json.loads(V4_DIAG_JSON.read_text(encoding="utf-8"))
    assert d["master_v2_sha256"] == expected_sha
    assert d["master_v2_sites"] == 176
    assert d["master_v2_countries"] == 10

    rob = d["v2_vs_v1_baseline_robustness"]
    assert abs(rob["ch4_fc_drift_pct"]) < 6.0
    assert abs(rob["n2o_fc_drift_pct"]) < 1.0

    # Gridded NetCDF exact 720x1440 alignment
    ds = xr.open_dataset(V4_GRID_NC)
    assert ds["baseline_fc_ch4_gg_yr"].shape == (720, 1440)
    assert ds["ssp245_unit_ch4_fresh_bau_tg_km2"].shape == (720, 1440)
    ds.close()


def test_grace_depletion_concentration_and_dry_season_synchronicity() -> None:
    d = json.loads(COMBINED_JSON.read_text(encoding="utf-8"))
    g = d["grace_aquifer_coupling"]
    zones = g["hydrological_redline_zones"]

    # Evaporation intensity concentration: blue-water share MUST exceed pond area share (> 1.2x)
    for z in (
        "GRACE_Depletion_lt_neg0p5",
        "GRACE_Severe_lt_neg1p0",
        "High_Water_Stress_BWS_ge_3",
        "Dual_Redline_GRACE_and_BWS",
    ):
        assert zones[z]["freshwater_net_bluewater_share_pct"] > zones[z]["inland_freshwater_area_pct"]
        assert zones[z]["water_to_area_concentration_ratio"] > 1.20

    # Targeted 20% WPV shading inside GRACE depletion funnels saves substantial non-renewable water
    assert zones["GRACE_Depletion_lt_neg0p5"]["wpv20_exact_bluewater_saved_km3_yr"] > 3.5

    # Major GRACE depletion plains show strong dry-season 4-month concentration (> 50% in IGP & NCP)
    basins = {r["basin"]: r for r in g["major_grace_depletion_basins_dry_season"]}
    assert basins["Indo_Gangetic_Ganges_Brahmaputra"]["peak_4mo_dry_share_pct"] > 50.0
    assert basins["North_China_HuangHuaiHai_Plain"]["peak_4mo_dry_share_pct"] > 50.0
    assert basins["Indo_Gangetic_Ganges_Brahmaputra"]["mean_grace_dtws_cm_yr"] < -0.5
    assert basins["North_China_HuangHuaiHai_Plain"]["mean_grace_dtws_cm_yr"] < -0.5

    ds_bw = xr.open_dataset(GRACE_BW_NC)
    assert ds_bw["enet_monthly_deficit_mm_yr"].shape == (720, 1440)
    ds_bw.close()


def test_pixel_pareto_hard_redlines_exact_protein_and_convexity() -> None:
    d = json.loads(COMBINED_JSON.read_text(encoding="utf-8"))
    opt = d["pixel_pareto_optimization"]
    assert opt["domain_summary"]["n_active_pond_cells"] >= 32753

    bau = opt["benchmarks"]["bau_proportional_expansion"]
    prim = opt["primary_strict_zero_cropland"]
    sens = opt["sensitivity_relaxed_modified_lowlands"]

    # 1. Check ALL 41 Pareto points in BOTH Primary Strict & Sensitivity scenarios
    for suite in (prim, sens):
        pts = suite["pareto_41_points"]
        assert len(pts) == 41
        for p in pts:
            # Exact protein target == +2.7300 Mt yr^-1
            assert p["protein_mt_yr"] == pytest.approx(2.7300, abs=1e-4)
            # Zero mangrove encroachment
            assert p["mangrove_imta_km2"] == 0.0
            # Zero new inland freshwater ponds in GRACE depletion OR high-BWS funnels
            assert p["grace_new_inland_km2"] == 0.0
            assert p["bws_new_inland_km2"] == 0.0
            assert p["grace_new_bluewater_km3_yr"] == 0.0

        # Strict monotonicity & convexity of the 41-point frontier
        props = suite["frontier_properties"]
        assert props["monotone_water_increasing"] is True
        assert props["monotone_ch4_decreasing"] is True
        assert props["strictly_convex"] is True

        w = np.array([p["water_net_delta_km3_yr"] for p in pts])
        c = np.array([p["ch4_net_delta_tg_yr"] for p in pts])
        assert np.all(np.diff(w) >= -1e-5)
        assert np.all(np.diff(c) <= 1e-5)

    # 2. Pareto Knee strongly outperforms BAU on BOTH CH4 and Blue-Water, and reverses GRACE depletion
    pk = prim["pareto_knee"]
    assert pk["ch4_net_delta_tg_yr"] < bau["ch4_net_delta_tg_yr"]
    assert pk["water_net_delta_km3_yr"] < bau["water_net_delta_km3_yr"]
    assert pk["ch4_expansion_reduction_vs_bau_pct"] > 50.0
    assert pk["water_expansion_reduction_vs_bau_pct"] > 60.0
    assert pk["grace_net_bluewater_delta_km3_yr"] <= 0.0  # Zero new + retrofit saving -> net negative GRACE draw!

    # 3. Dominance verification against 200 Monte Carlo feasible suboptimal allocations
    cloud = opt["mc_200_feasible_suboptimal_cloud"]
    assert len(cloud) == 200
    pts_p = prim["pareto_41_points"]
    w_front = np.array([p["water_net_delta_km3_yr"] for p in pts_p])
    c_front = np.array([p["ch4_net_delta_tg_yr"] for p in pts_p])
    # No feasible MC point can beat BOTH the frontier water and CH4 simultaneously
    for pt in cloud:
        wm = pt["water_net_delta_km3_yr"]
        cm = pt["ch4_net_delta_tg_yr"]
        # If wm is within [w_front.min(), w_front.max()], cm must be >= frontier(wm) - tol
        if wm < w_front[0] - 1e-4:
            pytest.fail(f"MC point water {wm} beat HiGHS global minimum water {w_front[0]}")
        if wm <= w_front[-1]:
            c_env = float(np.interp(wm, w_front, c_front))
            assert cm >= c_env - 1e-3, f"MC point ({wm}, {cm}) beat HiGHS frontier CH4 {c_env}"
        else:
            assert cm >= c_front[-1] - 1e-3, f"MC point CH4 {cm} beat HiGHS global minimum CH4 {c_front[-1]}"

    # 4. Pixel-by-pixel hard redline verification directly on the exported 720x1440 NetCDF!
    ds_con = xr.open_dataset(CONSTRAINTS_NC)
    ds_al = xr.open_dataset(ALLOC_NC)
    mangrove = ds_con["mangrove_exclusion_mask"].values > 0
    dtws = ds_con["grace_dtws_theilsen_cm_yr"].values
    bws = ds_con["aqueduct_bws_score"].values
    imta_strict_cap = ds_con["A_imta_saline_only_km2"].values

    inland_alloc = ds_al["pareto_knee_new_inland_fpv_km2"].values
    imta_strict_alloc = ds_al["pareto_knee_new_coastal_imta_strict_km2"].values
    imta_relax_alloc = ds_al["pareto_knee_new_coastal_imta_relaxed_km2"].values

    assert inland_alloc.shape == (720, 1440)
    assert float(np.sum(imta_strict_alloc[mangrove])) == 0.0
    assert float(np.sum(imta_relax_alloc[mangrove])) == 0.0
    assert float(np.sum(inland_alloc[np.isfinite(dtws) & (dtws < -0.5)])) == 0.0
    assert float(np.sum(inland_alloc[np.isfinite(bws) & (bws >= 3.0)])) == 0.0
    # Strict zero cropland displacement: every pixel <= A_imta_saline_only_km2
    assert np.all(imta_strict_alloc <= imta_strict_cap + 1e-4)

    ds_con.close()
    ds_al.close()
