# Aquifer depletion and nocturnal grid carbon traps reshape global aquaculture expansion

**Author:** Hongye Cao ([ORCID: 0000-0002-3830-1461](https://orcid.org/0000-0002-3830-1461))  
**Affiliation:** School of Geography and Environment, Xianyang Normal University, Xianyang, China  
**Contact:** `caohy@chd.edu.cn`  
**Repository:** [https://github.com/HongyeCao/global-aquaculture-pond-ghg-water](https://github.com/HongyeCao/global-aquaculture-pond-ghg-water)  
**Zenodo Archive (Concept DOI — All Versions):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604220.svg)](https://doi.org/10.5281/zenodo.25604220) (`10.5281/zenodo.25604220`; v1.1.0 `10.5281/zenodo.25785608`; v1.0.0 `10.5281/zenodo.25604221`)

---

## Scientific Overview

This repository provides the complete, end-to-end reproducible Python modeling, statistical validation, vector cartography, and manuscript verification pipeline accompanying *"Aquifer depletion and nocturnal grid carbon traps reshape global aquaculture expansion"* (release **`v1.1.0`**).

At native **$0.25^{\circ} \times 0.25^{\circ}$** spherical grid resolution (with exact ellipsoidal/spherical cell surface area weighting and strict HydroLAKES $<10\ \mathrm{km}^2$ overlap deduction), the framework integrates:

1. **Global Hybrid Coastal–Inland Pond (GHCIP) Mask (`src/v2_1_build_hybrid_pond_mask.py`)**: Fuses Sentinel-2 coastal aquaculture pond polygons (LCAP) with hydrologically, topographically, and biome-constrained inland aquaculture statistics ($100{,}122\ \mathrm{km}^2$ globally across $6{,}334$ active alluvial cells; $0.00\ \mathrm{km}^2$ in hyper-arid desert masks such as the western Sahara), achieving $0.00\%$ provincial/national census closure error and removing spatial overlap with natural small waterbodies.
2. **Three-Phase Full-Cycle Biogeochemical State Machine (`src/stage3_v4_flagship_model.py`)**: Anchored to a cryptographically locked (`SHA-256: cfaac46b2024...`), human-audited cross-continental multi-gas synthesis ($176$ dedicated aquaculture pond sites across $10$ countries; $304$ standardized $\mathrm{CH_4}$, $\mathrm{CO_2}$, and $\mathrm{N_2O}$ flux records, plus independent controls for $188$ unfed agricultural farm ponds and $31$ seasonal rice–fish systems), applying $1^{\circ} \times \mathrm{DOI}$ inverse spatial-cluster weighting and resolving steady-state flooded fluxes, exact analytical Jensen's inequality sub-monthly heatwave convexity ($J_{\mathrm{exact}} = \exp(\frac{1}{2}k^2\sigma_T^2)$), harvest drawdown ebullition, and off-season dry-bed pulses across 20 CMIP6 Earth System Models (`SSP1-2.6` to `SSP5-8.5`; 2000–2099).
3. **Subnational Diurnal Grid-Carbon Trap, Heatwave DO Hypoxia & Floating Solar Co-Benefits (`src/v4_2_subnational_diurnal_grid.py`, `src/v4_2_hypoxia_aeration_feedback.py`)**: Couples mechanical aeration with official subnational grids (China 31 provinces, India CEA v22.0, US EPA eGRID2023rev2, Ember 2024) and nocturnal respiration load ($f_{\mathrm{night}}=0.65$), plus 20-GCM Benson–Krause dissolved-oxygen hypoxia feedback and modular off-grid solar ($\sim 1\%$) / 20% floating solar cooling and water-saving co-benefits.
4. **GRACE Aquifer Coupling & 34,461-Cell Zero-Mangrove/Zero-Cropland HiGHS Spatial Optimization (`src/v4_1_build_grace_and_land_constraints.py`, `src/v4_3_grace_aquifer_coupling.py`, `src/v4_3_pixel_pareto_optimizer.py`)**: Couples monthly FAO-56 Penman–Monteith blue-water deficits with 2002–2024 NASA GRACE/GRACE-FO terrestrial water storage trends and WRI Aqueduct 4.0 water stress, solving a $103{,}383$-variable convex linear programme via HiGHS enforcing 0.0 ha mangrove/protected-area loss, 0.0 ha cropland displacement, and 0.0 $\mathrm{km}^2$ new freshwater ponds inside GRACE-depleting or high-stress basins.
5. **Uncertainty Propagation, AOA, SSOT & 38-Test QA (`src/aoa_diagnostics.py`, `src/v2_4_export_ssot_and_sourcedata.py`, `src/verify_manuscript.py`)**: $N = 20{,}000$ stratified Monte Carlo ensemble, Saltelli–Sobol ($S_1$, $S_T$) variance decomposition, $5^{\circ} \times 5^{\circ}$ nested-AICc spatial block CV, Meyer–Pebesma Area of Applicability (AOA), 479 auto-exported math-safe SSOT LaTeX macros, multi-sheet `output/Source_Data.xlsx`, 26 publication vector figures, and 38 automated physics/hydrology/BBox QA tests.

---

## Repository Structure

```text
├── config/project_config.yaml           # Central model parameters, IPCC AR6 GWPs & relative paths
├── data/processed/                      # SHA-256 locked CSV flux synthesis, exclusion log & diagnostics
│   ├── master_aquaculture_flux.csv
│   ├── master_aquaculture_flux.sha256
│   ├── data_exclusion_log.csv
│   ├── supplementary_rice_aquaculture_coculture.csv
│   └── supplementary_offseason_drainage.csv
├── src/
│   ├── units_and_physics.py             # Stoichiometric conversions, spherical area & hash utilities
│   ├── stage1_fetch_and_compile.py      # Stage 1: Open dataset ingestion & unit diagnostic report
│   ├── stage2_lock_master.py            # Stage 2: Human-audit SHA-256 lock & verification gatekeeper
│   ├── preprocess_spatial_and_climate.py# LCAP rasterization & 20-model CMIP6 regridding
│   ├── v2_1_build_hybrid_pond_mask.py   # GHCIP 0.25° hybrid mask & WorldClim 2.1 meteorology
│   ├── stage3_v2_flagship_model.py      # Stage 3: Full-cycle GHG, WPV, Penman-Monteith, MC & Sobol
│   ├── v2_3_plot_main_figures.py        # Stage 4: Main Figures 1–6 (vector PDF + 300 DPI PNG)
│   ├── v2_4_plot_extended_data.py       # Stage 4: Extended Data Figures 1–8
│   ├── v2_4_plot_supplementary.py       # Stage 4: Supplementary Figures S1–S12
│   ├── v2_4_export_ssot_and_sourcedata.py # Stage 4: SSOT LaTeX macros & 26-figure Source_Data.xlsx
│   ├── nsc_style.py                     # Publication typography, colormaps & BBox collision detector
│   ├── verify_manuscript.py             # Stage 5: Six-gate DOI, quota, pytest & Tectonic verifier
│   └── deploy_zenodo_archive.py         # Automated Zenodo REST API archive uploader & MD5 auditor
├── tests/
│   ├── test_gatekeepers.py              # Stoichiometry, spherical Earth closure & SHA-256 tests
│   ├── test_v2_physics.py               # GHCIP closure, zero-Sahara, Jensen, WPV & Pareto assertions
│   └── test_figure_qa.py                # 26-figure existence & 0 px² text/legend occlusion QA
├── manuscript/                          # LaTeX sources (main.tex, si.tex, references.bib, SSOT macros)
├── environment.yml                      # Conda environment specification (Python 3.12 + Tectonic)
├── pyproject.toml                       # Package & pytest metadata
├── CITATION.cff                         # Machine-readable citation metadata
├── .zenodo.json                         # Zenodo deposit metadata
└── LICENSE                              # MIT (code) & CC-BY-4.0 (derived datasets / Source_Data.xlsx)
```

---

## Installation

Create and activate the reproducible Conda environment (includes Python 3.12, geospatial/scientific stack, `pytest`, and `tectonic`):

```bash
conda env create -f environment.yml
conda activate nw-aqua-ghg
```

*(Optional editable install for development: `pip install -e .[dev]`)*

---

## Full End-to-End Reproduction Guide (Stage 1 to Stage 5)

### Stage 1 — Open Data Ingestion & Unit Diagnostics
Fetch upstream open datasets into `data/raw/` and generate pre-audit diagnostic tables in `data/interim/`:

```bash
python -m src.stage1_fetch_and_compile
```

### Stage 2 — Human-Audited Flux Lock Verification (Mandatory Gatekeeper)
Verify the cryptographic SHA-256 lock (`29ac7e5ed67e...`) on the audited master flux dataset before any modeling step (**never modify `data/processed/master_aquaculture_flux.csv`**):

```bash
python -m src.stage2_lock_master --verify
```

*(When re-locking after a fresh manual audit: `python -m src.stage2_lock_master --lock`)*

### Stage 3 — Spatial Preprocessing, GHCIP Hybrid Mask & Coupled Global Simulation
Rasterize coastal polygons, align CMIP6 & WorldClim meteorology to $0.25^{\circ}$, construct the HydroLAKES-deducted GHCIP mask, and run the flagship coupled model ($N=10{,}000$ Monte Carlo, Sobol, spatial block CV, WPV, Penman–Monteith, and Pareto optimization):

```bash
python -m src.preprocess_spatial_and_climate
python -m src.v2_1_build_hybrid_pond_mask
python -m src.stage3_v2_flagship_model
```

> **Fast-track using Zenodo archival NetCDFs:** If you download `ghcip_global_pond_mask_0p25deg.nc` and `v2_flagship_gridded_outputs.nc` from the Zenodo archive and place them in `data/processed/` and `output/`, respectively, you can immediately run Stage 4, Stage 5, and the full 23-test QA suite without re-downloading raw satellite/CMIP6 archives.

### Stage 4 — SSOT Export, `Source_Data.xlsx` & 26 Publication Vector Figures
Export all SSOT LaTeX macros (`manuscript/results_macros.tex`), the multi-sheet `output/Source_Data.xlsx`, and all 26 vector figures (Main Figs. 1–6, Extended Data Figs. 1–8, Supplementary Figs. S1–S12):

```bash
python -m src.v2_4_export_ssot_and_sourcedata
python -m src.v2_3_plot_main_figures
python -m src.v2_4_plot_extended_data
python -m src.v2_4_plot_supplementary
```

### Stage 5 — Six-Gate Manuscript Verification & Tectonic PDF Compilation
Verify all BibTeX DOIs against live Crossref/DataCite metadata, enforce word-count and display-item quotas, run the full QA test suite, and compile `manuscript/main.pdf` and `manuscript/Supplementary_Information.pdf`:

```bash
python -m src.verify_manuscript
```

---

## Running the 38 Physical, Hydrological & Cartographic QA Tests

Execute the complete 38-test automated quality-assurance suite covering stoichiometric conversions, ellipsoidal Earth-area closure, SHA-256 lock immutability (v1 & v2), GHCIP census closure, zero-Sahara hyper-arid enforcement, HydroLAKES non-double-counting, Jensen convexity, subnational diurnal grid & Benson–Krause hypoxia physics, GRACE depletion & 34,461-cell HiGHS zero-mangrove/zero-cropland Pareto bounds, and $0\ \mathrm{px}^2$ bounding-box collision checks across all 26 figures:

```bash
pytest -v
```

---

## Third-Party Primary Open Data Sources

All primary third-party inputs are publicly accessible under their original repositories and licenses:

| Dataset | Role in Pipeline | Source / Persistent Identifier |
| :--- | :--- | :--- |
| **Bastviken & Johnson (2025)** | Natural lake/reservoir baseline & CMIP6 climate ensemble framework | Zenodo [`10.5281/zenodo.17193077`](https://doi.org/10.5281/zenodo.17193077) |
| **LCAP Sentinel-2 Pond Polygons** (Wang et al. 2022) | Global 10 m coastal & deltaic aquaculture pond footprints | Zenodo [`10.5281/zenodo.5643036`](https://doi.org/10.5281/zenodo.5643036) |
| **Global Aquaculture Pond GHG Compilation** | Raw multi-gas pond chamber/ebullition flux synthesis (pre-Stage 2 audit) | Figshare [`32694315`](https://figshare.com/articles/dataset/32694315) |
| **WorldClim 2.1** (Fick & Hijmans 2017) | Monthly solar radiation, 2 m wind, vapour pressure, precipitation, Tmin/Tmax & elevation | [worldclim.org](https://www.worldclim.org/data/worldclim21.html) (`10.1002/joc.5086`) |
| **CRU-TS 4.06** (Harris et al. 2020) | High-resolution gridded monthly temperature climatology for site backfill validation | [crudata.uea.ac.uk](https://crudata.uea.ac.uk/cru/data/hrg/) (`10.1038/s41597-020-0453-3`) |
| **Ember Global Electricity Review 2024** | Contemporary national electricity generation carbon intensities ($\mathrm{g\ CO_2\text{-}eq\ kWh^{-1}}$) | [ember-energy.org](https://ember-energy.org/data/global-electricity-review-2024/) |
| **HydroLAKES v1.0** (Messager et al. 2016) | Global natural lake polygons for $<10\ \mathrm{km}^2$ water-surface overlap deduction | [hydrosheds.org](https://www.hydrosheds.org/products/hydrolakes) (`10.1038/ncomms13603`) |

---

## License

- **Software & Analysis Scripts:** Released under the [MIT License](LICENSE).
- **Derived Datasets & `Source_Data.xlsx`:** Released under the [Creative Commons Attribution 4.0 International License (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
