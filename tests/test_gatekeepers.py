"""Unit tests locking stoichiometry, spherical Earth area closure, and double-counting masks.
Compatible with both `pytest` and `python -m unittest`.
"""

import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.units_and_physics import (
    MW_C,
    MW_CH4,
    MW_N2,
    MW_N2O,
    compute_grid_area_m2,
    compute_sha256,
    convert_flux_to_mg_m2_d,
    scale_flux_with_temperature,
)
from src.units_and_physics import deduct_natural_small_waterbody_overlap


class TestGatekeepers(unittest.TestCase):
    def test_stoichiometric_ch4_carbon_vs_molecule(self):
        # 12.011 mg CH4-C m-2 d-1 converts to 16.043 mg CH4 m-2 d-1
        converted = convert_flux_to_mg_m2_d(MW_C, "mg CH4-C m-2 d-1", "CH4")
        self.assertTrue(math.isclose(converted, MW_CH4, rel_tol=1e-6))

    def test_hourly_to_daily_n2o_nitrogen_conversion(self):
        # 1 ug N2O-N m-2 h-1 -> 24 * 1e-3 * (44.0128 / 28.0134) mg N2O m-2 d-1
        converted = convert_flux_to_mg_m2_d(1.0, "µg N2O-N m-2 h-1", "N2O")
        expected = 24.0 * 1e-3 * (MW_N2O / MW_N2)
        self.assertTrue(math.isclose(converted, expected, rel_tol=1e-6))

    def test_unknown_unit_raises_hard_error(self):
        with self.assertRaises(KeyError):
            convert_flux_to_mg_m2_d(10.0, "mg m-2", "CH4")

    def test_spherical_grid_area_earth_closure(self):
        lats, lons, area_m2 = compute_grid_area_m2(res_deg=0.25)
        self.assertEqual(area_m2.shape, (720, 1440))
        self.assertAlmostEqual(float(lats[0]), -89.875, places=6)
        self.assertAlmostEqual(float(lons[0]), -179.875, places=6)
        total_km2 = float(area_m2.sum()) * 1e-6
        self.assertTrue(math.isclose(total_km2, 510_065_622.0, rel_tol=5e-4))
        self.assertLess(area_m2[0, 0], 0.01 * area_m2[360, 0])

    def test_double_counting_water_mask_deduction(self):
        nat = np.array([[0.05, 0.02], [0.80, 0.10]])
        aqua = np.array([[0.03, 0.04], [0.50, 0.00]])
        adj_nat, adj_aqua = deduct_natural_small_waterbody_overlap(nat, aqua)
        self.assertTrue(np.all(adj_nat >= 0.0))
        self.assertTrue(np.all(adj_nat + adj_aqua <= 1.0 + 1e-9))
        self.assertAlmostEqual(float(adj_nat[0, 0]), 0.02, places=7)
        self.assertAlmostEqual(float(adj_nat[0, 1]), 0.0, places=7)

    def test_temperature_scaling_identity_at_20c(self):
        val = scale_flux_with_temperature(45.0, temp_c=20.0, theta=1.22, t_ref_c=20.0)
        self.assertAlmostEqual(float(val), 45.0, places=7)

    def test_sha256_determinism(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sample.csv"
            p.write_text("id,flux\n1,12.5\n", encoding="utf-8")
            h1 = compute_sha256(p)
            h2 = compute_sha256(p)
            self.assertEqual(h1, h2)
            self.assertEqual(len(h1), 64)


if __name__ == "__main__":
    unittest.main()
