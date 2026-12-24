# Adversarial Three-Reviewer Peer-Review Defense Audit (`Nature Water`)

**Manuscript**: *Grid carbon traps and water penalties reshape global aquaculture climate mitigation*  
**Date**: 2026-12-24 | **Stage-2 Lock**: `29ac7e5ed67e...` (Verified intact) | **Test Suite**: 22/22 Passed (`0 px²` BBox collisions, Sahara Desert = `0.0 km²`)

---

## Reviewer 1 — Aquatic Methane Biogeochemistry & Inland-Water Budgets Specialist

### Q1.1: *"Do your aquaculture pond emissions double-count small waterbodies already included in Bastviken & Johnson (2025) HydroLAKES global lake budgets?"*
- **Pre-embedded Quantitative Defense**: Explicitly resolved by cell-by-cell surface-fraction deduction (`src/units_and_physics.py::deduct_natural_small_waterbody_overlap`, Methods Eq. 4, Extended Data Fig. 2b–d). Exactly **24,966 km²** (**24.9%** of global GHCIP area) overlapping with HydroLAKES `<10 km²` natural waterbodies is deducted before integration, enforcing $f_{\mathrm{nat,ded}} + f_{\mathrm{pond}} \le 1.0$ across every $0.25^{\circ}$ grid cell (verified by `test_v2_1_zero_double_counting_water_mask`).

### Q1.2: *"How sensitive is your 11.9% steady-state underestimation claim to assumed drawdown burst multipliers (6.5×) and dry-bed N₂O pulses (5.5×)?"*
- **Pre-embedded Quantitative Defense**: Three independent safeguards are built into the manuscript:
  1. Direct observational anchoring to the archived Shanghai drained-pond measurements (`1,949 mg CO₂ m⁻² d⁻¹`, `1.6×` flooded base; Fig. 2d).
  2. Two-dimensional continuous parameter sensitivity surfaces across drawdown duration (`3–14 d`), burst multiplier (`3×–10×`), sun-drying duration (`10–45 d`), and nitrification multiplier (`2×–9×`) in **Extended Data Fig. 6a,b** + tornado perturbations in **Extended Data Fig. 8a**.
  3. Global Saltelli–Sobol variance decomposition (`N = 20,000`; Fig. 6b, Supplementary Table S4) proving that three-phase pulse parameter uncertainty contributes only **$S_1 = 0.9\%, S_T = 1.3\%$** of end-of-century CH₄ variance, whereas field flux EFs dominate ($S_T = 60.1\%$).

### Q1.3: *"Are your global CH₄ totals consistent with prior national and global bottom-up benchmarks, and did your freshwater/marine calibration avoid outlier leverage?"*
- **Pre-embedded Quantitative Defense**: Yes. Anchoring freshwater ratio calibration strictly to the unbiased observed freshwater mean (`177.9 mg CH₄ m⁻² d⁻¹`, preventing spillover from a single marine outlier) yields China steady-state **`1.74 Tg CH₄ yr⁻¹`** / full-cycle **`1.93 Tg CH₄ yr⁻¹`** (directly matching Dong et al. 2023 *ES&T* `~1.8–2.4 Tg yr⁻¹`) and global steady-state **`6.66 Tg yr⁻¹`** / full-cycle **`7.47 Tg yr⁻¹`** (95% CI: `3.63–13.60 Tg yr⁻¹`, squarely within Yuan et al. 2019 *Nature Climate Change* `6.04 [3.7–9.4] Tg yr⁻¹`). Moreover, `5°` spatial block cross-validation with nested AICc sparse selection (`EPV >= 10`) yields positive out-of-sample skill across all three gases (`CH₄ ρ = 0.207`, `CO₂ ρ = 0.414`, `N₂O ρ = 0.254`; Extended Data Fig. 5), and 30%–50% tropical/African rarefaction confirms median stability within `±6%` (Supplementary Fig. S10).

---

## Reviewer 2 — Global Hydrology, Remote Sensing & Spatial Upscaling Specialist

### Q2.1: *"Does disaggregating national inland pond statistics onto 0.25° grids create artificial country-block smearing across deserts, mountains, or tropical rainforests?"*
- **Pre-embedded Quantitative Defense**: Completely eliminated in V2.1-Rev2 (`src/v2_1_build_hybrid_pond_mask.py`, Methods Eq. 3). Uniform country-wide background weights are strictly forbidden. Hard zero-masks exclude (a) hyper-arid deserts (`MAP < 180 mm yr⁻¹` without perennial river corridors or LCAP oases, explicitly excluding endorheic playas like the Qattara Depression), (b) alpine/steep/permafrost terrain (`elev > 1,800 m`, `slope > 280 m`, `MAT < 0°C`, `|lat| > 60°`), and (c) undisturbed equatorial rainforest interiors (`MAP > 2,150 mm`, `|lat| < 11.5°`). Automated unit test `test_v2_1_sahara_desert_strictly_zero` enforces **`0.0000 km²`** ponds across the western Sahara (`22°–29°N, 25°–29.5°E`), concentrating Egyptian culture strictly along the Nile Delta and Nile Valley, while achieving **`0.000%`** maximum closure error across 29 Chinese provinces and 43 countries (Extended Data Fig. 1). All maps render native `0.25° × 0.25°` cells strictly masked to `≥ 1.0 ha`.

### Q2.2: *"Did you conflate India's millions of hectares of seasonal agricultural irrigation tanks with dedicated fed aquaculture ponds?"*
- **Pre-embedded Quantitative Defense**: Strictly resolved. India's freshwater aquaculture footprint is calibrated strictly to FAO / Indian Department of Fisheries dedicated aquaculture ponds (`9,800 km²` freshwater + `2,123 km²` Sentinel-2 LCAP coastal brackish = **`11,923 km²` [`1.19 Mha`]**, inside the `1.1–1.25 Mha` official dedicated-pond range), stripping out seasonal irrigation tanks already accounted for in HydroLAKES. Consequently, China ranks #1 (`1.93 -> 5.75 Tg CH₄ yr⁻¹`) and India ranks #2 (`1.39 -> 4.05 Tg CH₄ yr⁻¹`; Fig. 3d).

### Q2.3: *"Do your floating solar water-saving estimates improperly mix coastal seawater evaporation suppression with inland freshwater blue-water savings?"*
- **Pre-embedded Quantitative Defense**: Strictly separated throughout the model, figures, macros, and tables (Methods, Fig. 4d, Extended Data Table 2, Supplementary Fig. S8b). At 20% WPV coverage, **inland freshwater blue-water saved = `22.27 km³ H₂O yr⁻¹`** (offsetting **`45.8%`** of global `48.65 km³ yr⁻¹` net freshwater depletion), whereas **coastal marine/brackish evaporation suppression = `10.66 km³ yr⁻¹`** is strictly isolated and classified solely as a summer salinity-stabilization co-benefit.

---

## Reviewer 3 — Energy Systems, Blue-Food LCA & Climate Policy Specialist

### Q3.1: *"Are your floating photovoltaics (WPV) electricity yields overestimated by assuming 100% silicon packing, and do you double-count grid-exported electricity credits?"*
- **Pre-embedded Quantitative Defense**: Neither occurs. All WPV electricity calculations enforce realistic utility-scale array ground coverage ratio **`GCR = 0.50`**, system performance ratio **`PR = 0.80`**, and module efficiency **`η = 0.18`** (Methods Eq. 9), yielding a global technical ceiling of **`2,413 TWh yr⁻¹`** (`1,207 TWh yr⁻¹` across 50% contiguous deployable ponds). Crucially, exported surplus electricity (`2,310 TWh yr⁻¹`) is **strictly excluded** from our direct aquaculture Scope 1+2 abatement ledger. Furthermore, we explicitly distinguish **Tier-1 off-grid micro-WPV** (requiring only **`0.86%`** of total global pond area, or **`1.32%`** of the 65% under-aerated pond fleet itself, to supply 100% of mechanical aeration with zero transmission-grid burden) from **Tier-2 20% ecological WPV**.

### Q3.2: *"Does your 'aeration–grid carbon trap' rely solely on static GWP/GTP metric choices, or does it hold under physically consistent dynamic warming?"*
- **Pre-embedded Quantitative Defense**: Verified across both static AR6 metrics (GWP₂₀ `−106.5 Tg`, GWP₁₀₀ `−0.04 Tg` with **`99.9%`** coal-grid erosion, GTP₁₀₀ **`+44.7 Tg`** backfire across **`97.1%`** of global pond area; Fig. 4a–b) AND a continuous-emission IPCC AR6 two-box thermal impulse-response convolution $\Delta T(t)$ through 2100 (**Supplementary Note 5 & Fig. S11b**), confirming that cumulative Scope 2 CO₂ from coal grids erodes over half of long-term cooling compared to solar-powered aeration, while national SSP grid decarbonization pathways are explicitly mapped in **Extended Data Fig. 7**.

### Q3.3: *"Could your coastal brackish IMTA expansion recommendation inadvertently incentivize mangrove deforestation?"*
- **Pre-embedded Quantitative Defense**: Prevented by hard mathematical constraint in the 40-point convex Pareto optimizer (Methods Eq. 12, Fig. 5c, Extended Data Table 2). Coastal IMTA expansion is strictly capped at `22,000 km²` of already-modified, degraded saline-alkali coastal lowlands and abandoned salt pans with **`0.0 ha` mangrove conversion** (`ParetoMangroveLossHa = 0.0`, enforced by `test_mechanism_c_penman_evap_and_zero_mangrove_pareto`). Discussion explicitly calls for satellite-monitored wetland zoning to pair blue-carbon mangrove protection with IMTA retrofitting.
