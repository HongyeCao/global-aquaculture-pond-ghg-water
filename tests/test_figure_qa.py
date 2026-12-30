"""Strict 3-Layer Visual & Cartographic QA Gatekeeper Tests for All 26 Figures (Fig. 1-6, ED 1-8, SI S1-S12).

Enforces:
  1. Zero Text/Legend/AxisLabel BBox collision (> 0 px^2) via Matplotlib renderer.get_window_extent().
  2. Zero Line2D curve / reference line slicing across Text or Legend boxes.
  3. Zero Bivariate Legend vs GeoAxes Globe Outline overlap/crowding (< 8 px).
  4. Exact multi-map architecture count: 21 native 0.25-deg GeoAxes map panels across Fig. 1-Fig. 6
     (Fig1=5, Fig2=2, Fig3=4, Fig4=3, Fig5=3, Fig6=4), with zero interior header text boxes inside hotspot maps.
  5. All 26 PDF + 26 PNG figures, >= 200 SSOT macros, and Source_Data.xlsx exist on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from src.nsc_style import apply_nsc_rcparams, check_canvas_gutters, check_text_collisions
from src.v2_3_plot_main_figures import (
    build_fig1,
    build_fig2,
    build_fig3,
    build_fig4,
    build_fig5,
    build_fig6,
)


class TestFigureQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        apply_nsc_rcparams()
        cls.diag = json.loads(Path("output/v4_flagship_diagnostics.json").read_text(encoding="utf-8"))
        cls.df_master = pd.read_csv("data/processed/master_aquaculture_flux_v2.csv")
        cls.ds_grid = xr.open_dataset("output/v4_flagship_gridded_outputs.nc")
        cls.ds_temp = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.ds_grid.close()
        cls.ds_temp.close()

    def _assert_clean_figure(self, name: str, fig: plt.Figure, expected_geo_maps: int, check_gutter: bool = False) -> None:
        try:
            all_axes = list(fig.axes)
            for ax in fig.axes:
                for cax in getattr(ax, "child_axes", []):
                    if cax not in all_axes:
                        all_axes.append(cax)
            geo_axes = [ax for ax in all_axes if "geo" in ax.spines]
            self.assertEqual(
                len(geo_axes),
                expected_geo_maps,
                f"{name} expected {expected_geo_maps} native 0.25-deg GeoAxes maps, got {len(geo_axes)}",
            )
            # Ensure zero non-badge text headers are placed inside map frames (headers must sit outside y >= 0.99)
            for gi, gax in enumerate(geo_axes):
                for txt in gax.texts:
                    if txt.get_gid() in ("scalebar", "map_badge"):
                        continue
                    _, y_pos = txt.get_position()
                    self.assertGreaterEqual(
                        y_pos,
                        0.99,
                        f"{name} GeoAxes {gi} has interior text '{txt.get_text()[:24]}' at y={y_pos:.2f} occluding raster data!",
                    )
            warns = check_text_collisions(fig, name, max_overlap_px=0.0, check_lines=True, check_inset_globe=True)
            self.assertEqual(len(warns), 0, f"3-Layer QA collision(s) detected in {name}:\n" + "\n".join(warns))
            if check_gutter:
                g_frac, g_warns = check_canvas_gutters(fig, name, max_gutter_frac=0.065)
                self.assertEqual(len(g_warns), 0, f"Canvas gutter warning in {name} ({g_frac*100:.1f}%):\n" + "\n".join(g_warns))
        finally:
            plt.close(fig)

    def test_fig1_5maps_zero_occlusion(self) -> None:
        self._assert_clean_figure("Fig1", build_fig1(self.ds_grid, self.diag), expected_geo_maps=5, check_gutter=True)

    def test_fig2_2maps_zero_occlusion(self) -> None:
        self._assert_clean_figure("Fig2", build_fig2(self.df_master, self.ds_grid, self.diag), expected_geo_maps=2, check_gutter=True)

    def test_fig3_4maps_zero_occlusion(self) -> None:
        # 4 polar-cropped SSP maps + 4 embedded 2.4x Asia core insets = 8 GeoAxes
        self._assert_clean_figure("Fig3", build_fig3(self.ds_grid, self.ds_temp, self.diag), expected_geo_maps=8, check_gutter=True)

    def test_fig4_3maps_zero_occlusion(self) -> None:
        # 3 enlarged Pan-Asia-Africa color-flip maps + 3 mini Brazil low-carbon insets = 6 GeoAxes
        self._assert_clean_figure("Fig4", build_fig4(self.ds_grid, self.diag), expected_geo_maps=6, check_gutter=True)

    def test_fig5_3maps_zero_occlusion(self) -> None:
        self._assert_clean_figure("Fig5", build_fig5(self.ds_grid, self.diag), expected_geo_maps=3, check_gutter=True)

    def test_fig6_4maps_zero_occlusion(self) -> None:
        self._assert_clean_figure("Fig6", build_fig6(self.ds_grid, self.diag), expected_geo_maps=4, check_gutter=True)

    def test_cross_axes_ed_and_si_atlases_zero_occlusion(self) -> None:
        """Verify Cross-Axes axis-label vs GeoAxes perimeter & exterior legend clearance on ED_Fig3, ED_Fig5, ED_Fig7, and Fig_S4-S6."""
        import src.v2_4_plot_extended_data as ed
        import src.v2_4_plot_supplementary as si
        from src.nsc_style import CMAP_CH4, CMAP_MIT, CMAP_WATER

        ds_ghcip = xr.open_dataset("data/processed/ghcip_global_pond_mask_0p25deg.nc")
        ds_met = xr.open_dataset("data/processed/worldclim_meteo_0p25deg.nc")
        try:
            checks = [
                ("ED_Fig3", ed.build_ed_fig3(self.df_master, ds_ghcip, self.ds_temp, ds_met, self.ds_grid), 3),
                ("ED_Fig5", ed.build_ed_fig5(self.df_master, self.diag), 0),
                ("ED_Fig7", ed.build_ed_fig7(self.diag), 0),
                ("Fig_S4", si._build_gas_ssp_atlas(self.ds_grid, self.diag, "CH4", "baseline_fc_ch4_gg_yr", CMAP_CH4, 0.005, 25.0, "CH4"), 5),
                ("Fig_S5", si._build_gas_ssp_atlas(self.ds_grid, self.diag, "CO2", "baseline_fc_co2_gg_yr", CMAP_WATER, 0.02, 80.0, "CO2"), 5),
                ("Fig_S6", si._build_gas_ssp_atlas(self.ds_grid, self.diag, "N2O", "baseline_fc_n2o_mg_yr", CMAP_MIT, 0.05, 250.0, "N2O"), 5),
            ]
            for cname, fig, n_geo in checks:
                self._assert_clean_figure(cname, fig, expected_geo_maps=n_geo)
        finally:
            ds_ghcip.close()
            ds_met.close()

    def test_all_26_figures_and_ssot_exports_on_disk(self) -> None:
        main_pdfs = sorted(Path("output/figures/main").glob("*.pdf"))
        main_pngs = sorted(Path("output/figures/main").glob("*.png"))
        ed_pdfs = sorted(Path("output/figures/extended_data").glob("*.pdf"))
        ed_pngs = sorted(Path("output/figures/extended_data").glob("*.png"))
        si_pdfs = sorted(Path("output/figures/supplementary").glob("*.pdf"))
        si_pngs = sorted(Path("output/figures/supplementary").glob("*.png"))
        self.assertEqual(len(main_pdfs), 6)
        self.assertEqual(len(main_pngs), 6)
        self.assertEqual(len(ed_pdfs), 8)
        self.assertEqual(len(ed_pngs), 8)
        self.assertEqual(len(si_pdfs), 12)
        self.assertEqual(len(si_pngs), 12)
        for p in main_pdfs + main_pngs + ed_pdfs + ed_pngs + si_pdfs + si_pngs:
            self.assertGreater(p.stat().st_size, 10_000, f"Tiny/corrupt figure: {p}")
        macros_txt = Path("manuscript/results_macros.tex").read_text(encoding="utf-8")
        self.assertGreaterEqual(macros_txt.count("\\newcommand{"), 200)
        self.assertNotIn("TBD", macros_txt)
        self.assertTrue(Path("output/Source_Data.xlsx").stat().st_size > 20_000)


if __name__ == "__main__":
    unittest.main()
