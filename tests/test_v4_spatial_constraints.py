"""Verification tests for Phase V4.1 Task A (cross-continental flux audit) and
Task B (global 0.25 deg GRACE, Aqueduct 4.0 BWS, and zero-mangrove coastal land constraints).
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from src.stage3_global_grid_model import verify_hash_gate
from src.units_and_physics import compute_grid_area_m2


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class TestV4SpatialConstraintsAndFluxAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nc_path = Path("data/processed/v4_hydro_land_constraints_0p25deg.nc")
        cls.ghcip_path = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
        cls.cand_csv = Path("data/interim/v4_candidate_flux_audit.csv")
        cls.master_csv = Path("data/processed/master_aquaculture_flux.csv")

        cls.ds = xr.open_dataset(cls.nc_path)
        cls.ghcip = xr.open_dataset(cls.ghcip_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.ds.close()
        cls.ghcip.close()

    def test_grid_dimensions_and_exact_ghcip_alignment(self) -> None:
        """Grid must be exact (720, 1440) and aligned identically to GHCIP 0.25 deg."""
        self.assertEqual(self.ds.sizes["lat"], 720)
        self.assertEqual(self.ds.sizes["lon"], 1440)
        np.testing.assert_allclose(self.ds["lat"].values, self.ghcip["lat"].values, atol=1e-9)
        np.testing.assert_allclose(self.ds["lon"].values, self.ghcip["lon"].values, atol=1e-9)

        lats_ref, lons_ref, area_m2 = compute_grid_area_m2(0.25)
        np.testing.assert_allclose(self.ds["lat"].values, lats_ref, atol=1e-9)
        np.testing.assert_allclose(self.ds["lon"].values, lons_ref, atol=1e-9)
        np.testing.assert_allclose(
            self.ds["cell_area_km2"].values, area_m2 / 1e6, rtol=1e-5, atol=1e-4
        )
        for v in [
            "grace_dtws_ols_cm_yr",
            "grace_dtws_theilsen_cm_yr",
            "grace_dtws_mk_p",
            "grace_gw_depletion_mask",
            "aqueduct_bws_raw",
            "aqueduct_bws_score",
            "mangrove_frac_wc200",
            "mangrove_exclusion_mask",
            "wdpa_protected_frac",
            "A_imta_cap_km2",
        ]:
            self.assertIn(v, self.ds.data_vars)
            self.assertEqual(self.ds[v].shape, (720, 1440))

    def test_zero_mangrove_encroachment_hard_gatekeeper(self) -> None:
        """Every pixel with ESA WorldCover v200 class 95 or GMW v3 2020 mangroves MUST have A_imta_cap_km2 == 0.0."""
        cap = self.ds["A_imta_cap_km2"].values
        cap_sal = self.ds["A_imta_saline_only_km2"].values
        mg_wc = self.ds["mangrove_frac_wc200"].values > 0.0
        mg_gmw = self.ds["mangrove_frac_gmw2020"].values > 0.0
        mg_excl = self.ds["mangrove_exclusion_mask"].values == 1

        self.assertGreater(int(mg_wc.sum()), 500, "Expected global WorldCover v200 mangrove cells")
        self.assertGreater(int(mg_gmw.sum()), 500, "Expected global GMW v3 mangrove cells")
        self.assertEqual(float(cap[mg_wc].sum()), 0.0, "Non-zero IMTA cap on WorldCover mangrove pixel!")
        self.assertEqual(float(cap[mg_gmw].sum()), 0.0, "Non-zero IMTA cap on GMW mangrove pixel!")
        self.assertEqual(float(cap[mg_excl].sum()), 0.0, "Non-zero IMTA cap on mangrove exclusion pixel!")
        self.assertEqual(float(cap_sal[mg_excl].sum()), 0.0)

    def test_coastal_belt_and_wdpa_physical_bounds(self) -> None:
        """Non-zero IMTA cap pixels must be inside coastal lowland (<20m, <60km) and respect WDPA exclusion."""
        cap = self.ds["A_imta_cap_km2"].values
        cap_sal = self.ds["A_imta_saline_only_km2"].values
        dist = self.ds["dist_to_coast_km"].values
        low20 = self.ds["coastal_lowland_elev_lt20m_frac"].values
        wdpa = self.ds["wdpa_protected_frac"].values
        cell_km2 = self.ds["cell_area_km2"].values

        self.assertTrue(np.all(np.isfinite(cap)))
        self.assertTrue(np.all(cap >= 0.0))
        self.assertTrue(np.all(cap <= 0.25 * cell_km2 + 1e-3))
        self.assertTrue(np.all(cap_sal <= cap + 1e-4))
        self.assertGreater(float(cap.sum()), 10_000.0, "Global non-mangrove coastal IMTA cap unexpectedly tiny")

        pos = cap > 0.0
        self.assertTrue(np.all(dist[pos] < 60.0), "IMTA cap leaked inland beyond 60 km from coast!")
        self.assertTrue(np.all(low20[pos] > 0.0), "IMTA cap assigned to cell with zero <20 m lowland!")

        full_wdpa = wdpa >= 0.999
        self.assertEqual(float(cap[full_wdpa].sum()), 0.0, "Fully protected WDPA pixel has non-zero IMTA cap!")

    def test_grace_negative_trend_in_ganges_and_north_china_plains(self) -> None:
        """GRACE 2002-2024 deseasonalized OLS & Theil-Sen trends must be strongly negative in
        both the Indo-Gangetic Plain and the North China Plain.
        """
        lats = self.ds["lat"].values
        lons = self.ds["lon"].values
        area = self.ds["cell_area_km2"].values
        land = self.ds["land_frac"].values > 0.0
        ts = self.ds["grace_dtws_theilsen_cm_yr"].values
        ols = self.ds["grace_dtws_ols_cm_yr"].values
        sig_mask = self.ds["grace_gw_depletion_sig_mask"].values

        def _area_mean(arr: np.ndarray, lat0: float, lat1: float, lon0: float, lon1: float) -> tuple[float, int]:
            m = (
                (lats[:, None] >= lat0)
                & (lats[:, None] <= lat1)
                & (lons[None, :] >= lon0)
                & (lons[None, :] <= lon1)
                & land
                & np.isfinite(arr)
            )
            mean_val = float(np.sum(arr[m] * area[m]) / np.sum(area[m]))
            n_sig = int(sig_mask[m].sum())
            return mean_val, n_sig

        ncp_ts, ncp_sig = _area_mean(ts, 34.5, 40.0, 114.0, 119.0)
        ncp_ols, _ = _area_mean(ols, 34.5, 40.0, 114.0, 119.0)
        igp_ts, igp_sig = _area_mean(ts, 25.0, 31.0, 74.0, 86.0)
        igp_ols, _ = _area_mean(ols, 25.0, 31.0, 74.0, 86.0)

        self.assertLess(ncp_ts, -0.5, f"North China Plain Theil-Sen dTWS/dt={ncp_ts:.3f} should be < -0.5 cm/yr")
        self.assertLess(ncp_ols, -0.5, f"North China Plain OLS dTWS/dt={ncp_ols:.3f} should be < -0.5 cm/yr")
        self.assertGreater(ncp_sig, 50, "Expected significant depletion pixels in North China Plain")

        self.assertLess(igp_ts, -0.5, f"Indo-Gangetic Plain Theil-Sen dTWS/dt={igp_ts:.3f} should be < -0.5 cm/yr")
        self.assertLess(igp_ols, -0.5, f"Indo-Gangetic Plain OLS dTWS/dt={igp_ols:.3f} should be < -0.5 cm/yr")
        self.assertGreater(igp_sig, 100, "Expected significant depletion pixels in Indo-Gangetic Plain")

    def test_aqueduct_bws_physical_sanity(self) -> None:
        """WRI Aqueduct 4.0 BWS score must lie in [0, 5] and reflect high stress in NW India/NCP vs low in Amazon."""
        lats = self.ds["lat"].values
        lons = self.ds["lon"].values
        bws = self.ds["aqueduct_bws_score"].values
        valid = np.isfinite(bws)
        self.assertGreater(int(valid.sum()), 150_000)
        self.assertGreaterEqual(float(np.nanmin(bws)), 0.0)
        self.assertLessEqual(float(np.nanmax(bws)), 5.0 + 1e-4)

        nw_ind = (lats[:, None] >= 25.0) & (lats[:, None] <= 31.0) & (lons[None, :] >= 74.0) & (lons[None, :] <= 80.0) & valid
        ncp = (lats[:, None] >= 34.5) & (lats[:, None] <= 40.0) & (lons[None, :] >= 114.0) & (lons[None, :] <= 119.0) & valid
        usa_se = (lats[:, None] >= 30.0) & (lats[:, None] <= 38.0) & (lons[None, :] >= -92.0) & (lons[None, :] <= -80.0) & valid
        amazon = (lats[:, None] >= -8.0) & (lats[:, None] <= 0.0) & (lons[None, :] >= -70.0) & (lons[None, :] <= -55.0) & valid
        self.assertGreater(int(amazon.sum()), 1500, "Amazon Basin must have valid Aqueduct V4 coverage")
        self.assertGreater(int(usa_se.sum()), 1200, "SE USA must have valid Aqueduct V4 coverage")
        self.assertGreater(float(np.mean(bws[nw_ind])), 3.0, "NW India should show High-to-Extremely High BWS")
        self.assertGreater(float(np.mean(bws[ncp])), 3.5, "North China Plain should show High-to-Extremely High BWS")
        self.assertLess(float(np.mean(bws[amazon])), 1.0, "Amazon Basin should show Low BWS")

    def test_task_a_candidate_table_and_stage2_lock_integrity(self) -> None:
        """Master Stage-2 SHA-256 lock must remain untouched; candidate table must have valid schema & zero <2km same-DOI dupes."""
        with open("config/project_config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        verify_hash_gate(cfg)

        df = pd.read_csv(self.cand_csv)
        master = pd.read_csv(self.master_csv)
        expected_cols = [
            "site_id",
            "country",
            "continent",
            "lat",
            "lon",
            "salinity_class",
            "culture_guild",
            "gas_species",
            "raw_flux_value",
            "raw_flux_unit",
            "converted_flux_mg_m2_d",
            "water_temp_C",
            "doi",
            "source_table_or_file_url",
            "verification_status",
        ]
        self.assertEqual(list(df.columns), expected_cols)
        self.assertGreater(len(df), 300)
        self.assertGreaterEqual(df["continent"].nunique(), 5)
        self.assertTrue(df["converted_flux_mg_m2_d"].notna().all())
        self.assertTrue(df["doi"].astype(str).str.startswith("10.").all())

        # Verify zero <2 km & same-DOI duplicates against master_aquaculture_flux.csv
        m_pts = [
            (float(r["latitude"]), float(r["longitude"]), str(r["source_doi"]).strip().lower())
            for _, r in master.iterrows()
        ]
        for _, row in df.iterrows():
            c_doi = str(row["doi"]).strip().lower()
            c_lat, c_lon = float(row["lat"]), float(row["lon"])
            for m_lat, m_lon, m_doi in m_pts:
                if c_doi == m_doi:
                    self.assertGreaterEqual(
                        _haversine_km(c_lat, c_lon, m_lat, m_lon),
                        2.0,
                        f"Duplicate <2km same DOI leaked: {row['site_id']} ({c_doi})",
                    )


if __name__ == "__main__":
    unittest.main()
