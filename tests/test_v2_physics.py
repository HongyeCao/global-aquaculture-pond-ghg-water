"""Physical conservation and gatekeeper tests for Phase V2.1 & V2.2."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import xarray as xr

import yaml

from src.stage3_global_grid_model import verify_hash_gate
from src.stage3_v2_flagship_model import compute_penman_open_water_evap_mm_d


class TestV2FlagshipPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.diag_path = Path("output/v2_flagship_diagnostics.json")
        cls.ghcip_nc = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
        cls.diag = json.loads(cls.diag_path.read_text(encoding="utf-8"))

    def test_stage2_hash_lock_immutable(self) -> None:
        # Must never fail or modify master_aquaculture_flux.csv
        with open("config/project_config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        verify_hash_gate(cfg)

    def test_v2_1_ghcip_area_closure_and_inland_recovery(self) -> None:
        m = self.diag["v2_1_ghcip_mask_summary"]
        self.assertGreater(m["v2_ghcip_total_km2"], 95_000.0)
        self.assertLess(m["max_china_province_closure_err_pct"], 1.0)
        self.assertLess(m["max_global_country_closure_err_pct"], 1.0)
        # Verify major V1 inland blind spots are recovered
        hs = m["hotspot_recovery_verification"]
        self.assertGreater(hs["Jianghan_Plain_Hubei"]["v2_km2"], 4000.0)
        self.assertGreater(hs["Dongting_Poyang_Hunan_Jiangxi"]["v2_km2"], 3000.0)
        self.assertGreater(hs["Sichuan_Basin"]["v2_km2"], 900.0)
        self.assertGreater(hs["Ganges_Brahmaputra_Interior"]["v2_km2"], 1500.0)
        self.assertGreater(hs["Nigeria_Inland_Africa"]["v2_km2"], 800.0)
        # India dedicated pond calibration -> China ranks #1 and India #2 in baseline CH4
        top = self.diag["v2_top10_countries_ch4"]
        self.assertEqual(top[0]["country"], "China")
        self.assertEqual(top[1]["country"], "India")
        self.assertGreater(top[0]["baseline_ch4_tg"], top[1]["baseline_ch4_tg"])

    def test_v2_1_sahara_desert_strictly_zero(self) -> None:
        """Hard gatekeeper: Sahara Western Desert must have ZERO aquaculture ponds (no country-block smear)."""
        ds = xr.open_dataset(self.ghcip_nc)
        lats = ds["lat"].values
        lons = ds["lon"].values
        pa = ds["pond_area_km2"].values
        ds.close()
        sahara = (lats[:, None] >= 22.0) & (lats[:, None] <= 29.0) & (lons[None, :] >= 25.0) & (lons[None, :] <= 29.5)
        self.assertEqual(float(pa[sahara].sum()), 0.0, "Sahara Western Desert must have exactly 0.0 km2 ponds!")
        # Meanwhile Nile Delta + Valley must hold >1,000 km2 of Egyptian ponds
        nile = (lats[:, None] >= 24.0) & (lats[:, None] <= 31.8) & (lons[None, :] >= 29.8) & (lons[None, :] <= 33.0)
        self.assertGreater(float(pa[nile].sum()), 1200.0)

    def test_v2_1_zero_double_counting_water_mask(self) -> None:
        ds = xr.open_dataset(self.ghcip_nc)
        nat = ds["natural_small_lake_frac_deducted"].values
        pond = ds["pond_fraction_total"].values
        ds.close()
        self.assertTrue(np.all(nat >= -1e-9))
        self.assertTrue(np.all(pond >= 0.0))
        self.assertTrue(np.all(nat + pond <= 1.0 + 1e-6))

    def test_mechanism_a_jensen_convexity_and_underestimation(self) -> None:
        ma = self.diag["mechanism_a_full_cycle_and_heatwave_jensen"]["baseline_2000_2019"]
        # Jensen's inequality strictly > 1 for convex exponential theta^(T-T0)
        for gas in ["CH4", "CO2", "N2O"]:
            self.assertGreater(ma["jensen_mean_factor"][gas], 1.0)
        # Full-cycle exceeds flooded steady-state across all three AR6 metrics
        for h in ["gwp20", "gwp100", "gtp100"]:
            self.assertGreater(ma["full_cycle"]["CO2eq"][h], ma["steady_state"]["CO2eq"][h])
        # Sanity check: SSP1-2.6 CH4 warming+expansion amplification must be physically bounded [1.2x, 1.8x]
        ec = self.diag["mechanism_a_full_cycle_and_heatwave_jensen"]["end_century_2080_2099"]
        ratio_ssp1 = ec["SSP1-2.6"]["full_cycle"]["CH4_tg_yr"] / ma["full_cycle"]["CH4_tg_yr"]
        ratio_ssp5 = ec["SSP5-8.5"]["full_cycle"]["CH4_tg_yr"] / ma["full_cycle"]["CH4_tg_yr"]
        self.assertGreater(ratio_ssp1, 1.2)
        self.assertLess(ratio_ssp1, 1.8)
        self.assertGreater(ratio_ssp5, 2.2)
        self.assertLess(ratio_ssp5, 4.0)

    def test_mechanism_b_grid_trap_and_wpv_quadruple_synergy(self) -> None:
        mb = self.diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]
        # Grid aeration: net win on GWP20, net backfire on GTP100!
        self.assertLess(mb["grid_aeration_by_metric"]["gwp20"]["net_scope12_delta_tg"], 0.0)
        self.assertGreater(mb["grid_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 0.0)
        # WPV 20% physical bounds: cooling in [-1.6, -0.8] C, evap cut in [15, 22]%
        self.assertLessEqual(mb["wpv_mean_water_cooling_c"], -0.8)
        self.assertGreaterEqual(mb["wpv_mean_water_cooling_c"], -1.6)
        self.assertGreaterEqual(mb["wpv_evap_cut_pct"], 15.0)
        self.assertLessEqual(mb["wpv_evap_cut_pct"], 22.0)
        # WPV eliminates Scope 2 and beats grid aeration cleanly on GWP100 and GTP100
        self.assertEqual(mb["wpv_aeration_by_metric"]["gwp100"]["scope2_fossil_co2_tg"], 0.0)
        self.assertLess(
            mb["wpv_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"],
            mb["grid_aeration_by_metric"]["gwp100"]["net_scope12_delta_tg"],
        )
        self.assertLess(mb["wpv_aeration_by_metric"]["gtp100"]["net_scope12_delta_tg"], 0.0)
        # Patch 1: Strict hydrological separation of freshwater blue water vs marine salinity stabilization
        self.assertGreater(mb["wpv_inland_freshwater_blue_water_saved_km3_yr"], 20.0)
        self.assertLess(mb["wpv_inland_freshwater_blue_water_saved_km3_yr"], 30.0)
        self.assertGreater(mb["wpv_marine_evap_salinity_stabilization_km3_yr"], 8.0)
        # Patch 2: Realistic GCR=0.50, PR=0.80 WPV engineering yield & Tier-1 micro-WPV threshold
        self.assertEqual(mb["wpv_engineering_params"]["gcr"], 0.50)
        self.assertEqual(mb["wpv_engineering_params"]["pr"], 0.80)
        self.assertLess(mb["wpv_technical_ceiling_generation_twh_yr"], 3200.0)
        self.assertGreater(mb["wpv_technical_ceiling_generation_twh_yr"], 2000.0)
        self.assertAlmostEqual(
            mb["wpv_50pct_contiguous_deployable_twh_yr"],
            0.5 * mb["wpv_technical_ceiling_generation_twh_yr"],
            delta=1.0,
        )
        t1 = mb["tier1_micro_wpv_min_coverage_pct"]
        self.assertGreater(t1["global_fleet_aeration_self_sufficiency_pct"], 0.5)
        self.assertLess(t1["global_fleet_aeration_self_sufficiency_pct"], 3.0)
        # Patch 3: Nested AICc sparse spatial CV keeps N2O positive without overfitting
        cv = self.diag["spatial_block_cv_v2_multicovariate"]
        self.assertGreater(cv["CH4"]["nested_aicc_sparse_cv"]["spearman_rho"], 0.20)
        self.assertGreater(cv["CO2"]["nested_aicc_sparse_cv"]["spearman_rho"], 0.35)
        self.assertGreater(cv["N2O"]["nested_aicc_sparse_cv"]["spearman_rho"], 0.20)

    def test_mechanism_c_penman_evap_and_zero_mangrove_pareto(self) -> None:
        # Direct unit check of Penman-Monteith open-water physics
        t = np.full((12, 2), 25.0)
        srad = np.full((12, 2), 20_000.0)
        wind = np.full((12, 2), 2.5)
        vapr = np.full((12, 2), 2.0)
        elev = np.array([50.0, 200.0])
        lats = np.array([20.0, 30.0])
        e0 = compute_penman_open_water_evap_mm_d(t, srad, wind, vapr, elev, lats)
        self.assertTrue(np.all(e0 > 2.0) and np.all(e0 < 10.0))

        mc = self.diag["mechanism_c_blue_water_and_pareto"]
        self.assertGreater(mc["gross_open_water_evap_total_km3_yr"], mc["net_blue_water_depletion_baseline_km3_yr"])
        self.assertGreater(mc["net_blue_water_depletion_ssp585_km3_yr"], mc["net_blue_water_depletion_baseline_km3_yr"])
        knee = mc["pareto_knee_optimal"]
        self.assertEqual(knee["mangrove_loss_ha"], 0.0)
        self.assertGreater(knee["ch4_reduction_vs_bau_pct"], 40.0)
        self.assertGreater(knee["water_reduction_vs_bau_pct"], 40.0)

    def test_mc20k_and_sobol_bounds(self) -> None:
        mc = self.diag["monte_carlo_20k_and_sobol"]
        self.assertEqual(mc["n_draws"], 20_000)
        s1_sum = sum(mc["sobol_global_sensitivity"]["SSP5-8.5"]["first_order_S1_pct"].values())
        st_sum = sum(mc["sobol_global_sensitivity"]["SSP5-8.5"]["total_order_ST_pct"].values())
        self.assertGreater(s1_sum, 50.0)
        self.assertLessEqual(s1_sum, 105.0)
        self.assertGreaterEqual(st_sum, s1_sum)


if __name__ == "__main__":
    unittest.main()
