"""Phase V4.1b: Strict ecological-boundary merge of human-audited aquaculture pond flux sites,
independent archiving of agricultural/pastoral farm ponds, exclusion-log update, SHA-256 v2 lock,
pathway-controlled E20 calibration check, and Meyer & Pebesma (2021) AOA expansion diagnostics.

Strict Human Audit Ruling Enforced:
1. MERGE INTO `data/processed/master_aquaculture_flux_v2.csv` (Dedicated Open-Water Aquaculture Ponds):
   - Replace single Rio summary row `AQ_0188` (`10.3389/frwa.2023.1256799`, `site_row_id=184`) with the
     52 independent Brazilian freshwater aquaculture ponds from DANS `10.17026/dans-zhf-zx7m` (aggregated
     strictly 1 row per independent pond x gas; `flux_pathway` tagged `total_diff_plus_ebul` vs `diffusive_only`).
   - Czech Republic Dehtar hyper-eutrophic carp fishpond (`10.5194/bg-20-4273-2023`, Zenodo `7524355`):
     aggregate the 3 summer monthly campaigns from the same pond into 1 independent site mean to eliminate
     spatial pseudoreplication (`flux_pathway = total_diff_plus_ebul`).
   - Czech Republic South Bohemia semi-intensive carp fishponds (`10.3354/aei00296`, Rutegwa et al. 2019):
     2 pond-group sites explicitly tagged `flux_pathway = diffusive_only` and controlled via pathway
     covariate in empirical-Bayes / log-linear E20 calibration so diffusive-only records do not artificially
     depress total flux E20.
   - India Tamil Nadu Thanjavur Fish Ponds (`10.1111/gcb.12575`, Panneer Selvam et al. 2014):
     merge ONLY confirmed fish ponds `TSFP1` and `TSFP2`; reject temple pond `THKp1` to exclusion log.
   - Vietnam Bac Lieu brackish shrimp nursery ponds (`10.1016/j.heliyon.2024.e35759`, `Lb-N` & `HDPE-N`).
2. ARCHIVE SEPARATELY (`data/processed/supplementary_agricultural_farm_ponds.csv`):
   - Australia 87 pastoral/agricultural farm dams (Malerba 2022, Ollivier 2019, Grinham 2018) +
     Canada 101 prairie snowmelt agricultural dugouts (Webb 2019) = 188 sites (NEVER mixed into aquaculture
     master calibration; retained for 3-tier trophic comparison with fed aquaculture & rice-aquaculture).
3. UPDATE `data/processed/data_exclusion_log.csv` (idempotently):
   - Append Denmark 3 non-aquaculture open-land ponds (`10.1007/s10533-024-01124-4`), Sweden 2 landscape/
     agricultural ponds (`10.1111/gcb.15762`), India temple pond `THKp1` (`10.1111/gcb.12575`), and Vietnam
     rice-shrimp rotation grow-out plots (`10.1016/j.heliyon.2024.e35759`).
4. Preserve original v1 `master_aquaculture_flux.csv` and `master_aquaculture_flux.sha256` untouched;
   lock `master_aquaculture_flux_v2.csv` -> `master_aquaculture_flux_v2.sha256`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from src.aoa_diagnostics import compute_aoa_diagnostics
from src.units_and_physics import compute_sha256

MASTER_V1_CSV = Path("data/processed/master_aquaculture_flux.csv")
MASTER_V1_SHA = Path("data/processed/master_aquaculture_flux.sha256")
CANDIDATE_CSV = Path("data/interim/v4_candidate_flux_audit.csv")
EXCLUSION_LOG_CSV = Path("data/processed/data_exclusion_log.csv")
RICE_COCULTURE_CSV = Path("data/processed/supplementary_rice_aquaculture_coculture.csv")

MASTER_V2_CSV = Path("data/processed/master_aquaculture_flux_v2.csv")
MASTER_V2_SHA = Path("data/processed/master_aquaculture_flux_v2.sha256")
SUPP_FARM_PONDS_CSV = Path("data/processed/supplementary_agricultural_farm_ponds.csv")
OUT_DIAG_JSON = Path("output/v4_1b_master_merge_and_aoa_diagnostics.json")

CMIP6_NC = Path("data/processed/cmip6_20model_tas_0p25deg.nc")
WORLDCLIM_NC = Path("data/processed/worldclim_meteo_0p25deg.nc")
GHCIP_NC = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
V2_GRID_NC = Path("output/v2_flagship_gridded_outputs.nc")


def infer_ecoclimatic_zone(lat: float) -> str:
    alat = abs(float(lat))
    if alat <= 26.5:
        return "tropical_subtropical"
    if alat <= 55.0:
        return "temperate"
    return "boreal_arctic"


def lookup_gridded_mat_map(
    lat: float,
    lon: float,
    lats: np.ndarray,
    lons: np.ndarray,
    mat_grid: np.ndarray,
    map_grid: np.ndarray,
) -> tuple[float, float]:
    ilat = int(np.argmin(np.abs(lats - lat)))
    ilon = int(np.argmin(np.abs(lons - lon)))
    m_t = float(mat_grid[ilat, ilon])
    m_p = float(map_grid[ilat, ilon])
    return (round(m_t, 2) if np.isfinite(m_t) else np.nan), (round(m_p, 1) if np.isfinite(m_p) else np.nan)


def map_species_group(guild: str) -> str:
    g = str(guild).lower()
    if "shrimp" in g or "prawn" in g:
        return "shrimp_prawn"
    if "crab" in g:
        return "crab"
    if "bivalve" in g or "clam" in g:
        return "bivalve"
    if "mixed" in g or "polyculture" in g:
        return "finfish_polyculture"
    return "finfish"


def fit_pathway_controlled_e20(df: pd.DataFrame) -> dict[str, Any]:
    """Compare unadjusted vs pathway-controlled log-linear CH4 E20 (evaluated at total flux pathway,
    i.e. I(diffusive_only)=0) so diffusive-only records (e.g. Rutegwa 2019) cannot depress total E20.
    """
    ch4 = df[(df["gas_species"].str.upper() == "CH4") & (df["flux_mg_m2_d"] > 0)].copy()
    ch4 = ch4[ch4["water_temp_c"].notna()].copy()
    y = np.log(ch4["flux_mg_m2_d"].to_numpy(dtype=float))
    is_mar = (ch4["water_salinity_class"].str.lower() == "marine_brackish").astype(float).to_numpy()
    t_off = ch4["water_temp_c"].to_numpy(dtype=float) - 20.0
    is_dif = (ch4["flux_pathway"].astype(str) == "diffusive_only").astype(float).to_numpy()

    def _fit(X: np.ndarray, eval_diff_zero: bool = False) -> dict[str, float]:
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        b_t = float(np.clip(b[2], 0.0, 0.25))
        b_use = b.copy()
        b_use[2] = b_t
        if eval_diff_zero and X.shape[1] == 4:
            # Anchor smearing calibration strictly to non-diffusive-only freshwater observations
            fr_tot = (is_mar == 0.0) & (is_dif == 0.0)
            pred_log = b_use[0] + b_use[1] * is_mar + b_use[2] * t_off + b_use[3] * is_dif
            cal_fr = float(ch4.loc[fr_tot, "flux_mg_m2_d"].mean() / np.mean(np.exp(pred_log[fr_tot])))
            e20_fr_temp = float(np.exp(b_use[0] + b_use[2] * (16.5 - 20.0)) * cal_fr)
            e20_fr_trop = float(np.exp(b_use[0] + b_use[2] * (24.5 - 20.0)) * cal_fr)
            e20_ma_trop = float(np.exp(b_use[0] + b_use[1] + b_use[2] * (24.5 - 20.0)) * cal_fr)
            return {
                "n_ch4": int(len(ch4)),
                "n_diffusive_only": int(is_dif.sum()),
                "b_temp": round(b_t, 5),
                "theta": round(float(np.exp(b_t)), 4),
                "b_diffusive_only_log_shift": round(float(b_use[3]), 4),
                "diffusive_to_total_ratio": round(float(np.exp(b_use[3])), 4),
                "e20_fresh_temperate_mg_m2_d": round(e20_fr_temp, 2),
                "e20_fresh_tropical_mg_m2_d": round(e20_fr_trop, 2),
                "e20_marine_tropical_mg_m2_d": round(e20_ma_trop, 2),
            }
        fr_m = is_mar == 0.0
        pred_log = b_use[0] + b_use[1] * is_mar + b_use[2] * t_off
        cal_fr = float(ch4.loc[fr_m, "flux_mg_m2_d"].mean() / np.mean(np.exp(pred_log[fr_m])))
        return {
            "n_ch4": int(len(ch4)),
            "n_diffusive_only": int(is_dif.sum()),
            "b_temp": round(b_t, 5),
            "theta": round(float(np.exp(b_t)), 4),
            "e20_fresh_temperate_mg_m2_d": round(float(np.exp(b_use[0] + b_use[2] * (16.5 - 20.0)) * cal_fr), 2),
            "e20_fresh_tropical_mg_m2_d": round(float(np.exp(b_use[0] + b_use[2] * (24.5 - 20.0)) * cal_fr), 2),
            "e20_marine_tropical_mg_m2_d": round(float(np.exp(b_use[0] + b_use[1] + b_use[2] * (24.5 - 20.0)) * cal_fr), 2),
        }

    X_base = np.column_stack([np.ones(len(ch4)), is_mar, t_off])
    res_unadj = _fit(X_base, eval_diff_zero=False)
    if is_dif.sum() > 0:
        X_ctrl = np.column_stack([np.ones(len(ch4)), is_mar, t_off, is_dif])
        res_ctrl = _fit(X_ctrl, eval_diff_zero=True)
    else:
        res_ctrl = res_unadj
    return {"unadjusted": res_unadj, "pathway_controlled_total_flux": res_ctrl}


def main() -> None:
    sha_v1_before = compute_sha256(MASTER_V1_CSV)
    df_v1 = pd.read_csv(MASTER_V1_CSV)
    df_cand = pd.read_csv(CANDIDATE_CSV)

    # Load climatology grids for MAT/MAP lookup & AOA
    ds_t = xr.open_dataset(CMIP6_NC)
    ds_met = xr.open_dataset(WORLDCLIM_NC)
    ds_g = xr.open_dataset(GHCIP_NC)
    ds_o = xr.open_dataset(V2_GRID_NC)
    lats = ds_g["lat"].values
    lons = ds_g["lon"].values
    with np.errstate(all="ignore"):
        mat_grid = np.nanmean(ds_t["tas_baseline"].values, axis=0)
    map_grid = np.nansum(ds_met["prec_mm_mo"].values, axis=0)

    # -------------------------------------------------------------------------
    # 1. Start from v1, tag flux_pathway, and remove superseded summary AQ_0188
    # -------------------------------------------------------------------------
    df_v1_base = df_v1.copy()
    df_v1_base["flux_pathway"] = "total_or_chamber_v1"
    df_v1_base["dataset_version_tag"] = "v1_locked_118"
    aq188_mask = df_v1_base["record_id"] == "AQ_0188"
    assert int(aq188_mask.sum()) == 1, "Expected single AQ_0188 summary row to replace"
    df_v1_kept = df_v1_base[~aq188_mask].copy().reset_index(drop=True)

    next_site_id = int(df_v1["site_row_id"].max()) + 1
    next_rec_num = len(df_v1) + 1
    new_rows: list[dict[str, Any]] = []

    def _append_site_rows(
        site_records: list[dict[str, Any]],
        province: str,
        sampling_date: str,
        aeration_status: str,
        feeding_regime: str,
        ref_code: str,
        ref_citation: str,
    ) -> None:
        nonlocal next_site_id, next_rec_num
        sid = next_site_id
        next_site_id += 1
        for rec in site_records:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
            g_mat, g_map = lookup_gridded_mat_map(lat, lon, lats, lons, mat_grid, map_grid)
            wt = rec["water_temp_C"]
            if pd.notna(wt) and np.isfinite(float(wt)):
                wt_val = round(float(wt), 3)
                tsrc = rec["temp_source"]
            else:
                wt_val = g_mat
                tsrc = "gridded_cmip6_baseline_MAT"
            new_rows.append(
                {
                    "record_id": f"AQ_{next_rec_num:04d}",
                    "site_row_id": sid,
                    "source_doi": rec["doi"],
                    "latitude": round(lat, 6),
                    "longitude": round(lon, 6),
                    "country": rec["country"],
                    "province": province,
                    "sampling_date": sampling_date,
                    "ecoclimatic_zone": infer_ecoclimatic_zone(lat),
                    "water_salinity_class": rec["salinity_class"],
                    "species_group": map_species_group(rec["culture_guild"]),
                    "aeration_status": aeration_status,
                    "feeding_regime": feeding_regime,
                    "gas_species": rec["gas_species"],
                    "flux_mg_m2_d": round(float(rec["converted_flux_mg_m2_d"]), 6),
                    "water_temp_c": wt_val,
                    "temp_source": tsrc,
                    "reported_mat_c": g_mat,
                    "reported_map_mm": g_map,
                    "raw_flux_value": round(float(rec["raw_flux_value"]), 6),
                    "raw_flux_unit": rec["raw_flux_unit"],
                    "unit_correction_flag": "none",
                    "reference_code": ref_code,
                    "reference_citation": ref_citation,
                    "flux_pathway": rec["flux_pathway"],
                    "dataset_version_tag": "v4_1b_audited_expansion",
                }
            )
            next_rec_num += 1

    # (i) Brazil 52 independent freshwater aquaculture ponds (Vroom et al. 2023, replacing AQ_0188)
    bra = df_cand[df_cand["doi"] == "10.3389/frwa.2023.1256799"].copy()
    # Explicitly guarantee 1 row per independent pond x gas (mean if multiple entries)
    bra_agg = (
        bra.groupby(["site_id", "gas_species"], as_index=False)
        .agg(
            {
                "country": "first",
                "lat": "mean",
                "lon": "mean",
                "salinity_class": "first",
                "culture_guild": "first",
                "raw_flux_value": "mean",
                "raw_flux_unit": "first",
                "converted_flux_mg_m2_d": "mean",
                "water_temp_C": "mean",
                "doi": "first",
                "verification_status": "first",
            }
        )
    )
    assert bra_agg["site_id"].nunique() == 52, f"Expected 52 Brazil ponds, got {bra_agg['site_id'].nunique()}"
    for site_key, grp in bra_agg.groupby("site_id"):
        recs = []
        for _, r in grp.iterrows():
            d = r.to_dict()
            vs = str(d["verification_status"])
            if d["gas_species"] == "CH4":
                # In Vroom et al. (2023) DANS metadata: CH4_tot = chamber + funnel ebullition;
                # CH4_tot_avg = floating chamber including bubble events ("noisy"). Neither is
                # boundary-layer diffusive_only (unlike Rutegwa 2019).
                d["flux_pathway"] = "total_chamber_incl_bubbles" if "diffusive_only" in vs else "total_diff_plus_ebul"
            else:
                d["flux_pathway"] = "diffusive_chamber"
            d["temp_source"] = "reported_onsite_air_T_proxy"
            recs.append(d)
        _append_site_rows(
            recs,
            province="Minas Gerais / Rio de Janeiro",
            sampling_date="2019-11-01",
            aeration_status="unspecified",
            feeding_regime="fed",
            ref_code="Ref90_V4",
            ref_citation=(
                "Vroom RJE, Kosten S, Almeida RM, et al. Widespread dominance of methane ebullition over "
                "diffusion in freshwater aquaculture ponds. Frontiers in Water 2023; 5: 1256799 "
                "(DANS dataset doi:10.17026/dans-zhf-zx7m)."
            ),
        )

    # (ii-a) Czech Republic Dehtar carp fishpond (Znachor et al. 2023) -> aggregate 3 campaigns to 1 site mean!
    zna = df_cand[df_cand["doi"] == "10.5194/bg-20-4273-2023"].copy()
    assert len(zna) == 3, f"Expected 3 campaign rows for Dehtar pond, got {len(zna)}"
    zna_mean_mmol = float(zna["raw_flux_value"].mean())
    zna_mean_mg = float(zna["converted_flux_mg_m2_d"].mean())
    zna_mean_t = float(zna["water_temp_C"].mean())
    _append_site_rows(
        [
            {
                "country": "Czech Republic",
                "lat": float(zna["lat"].iloc[0]),
                "lon": float(zna["lon"].iloc[0]),
                "salinity_class": "freshwater",
                "culture_guild": "finfish_common_carp",
                "gas_species": "CH4",
                "raw_flux_value": zna_mean_mmol,
                "raw_flux_unit": "mmol CH4 m-2 d-1",
                "converted_flux_mg_m2_d": zna_mean_mg,
                "water_temp_C": zna_mean_t,
                "doi": "10.5194/bg-20-4273-2023",
                "flux_pathway": "total_diff_plus_ebul",
                "temp_source": "reported_in_situ_water_T_3campaign_mean",
            }
        ],
        province="South Bohemia (Dehtar)",
        sampling_date="2019-08-01",
        aeration_status="unaerated",
        feeding_regime="fed",
        ref_code="Ref93_V4",
        ref_citation=(
            "Znachor P, Nedoma J, Kolar V, Matousu A. Spatial and temporal variability of methane emissions "
            "and environmental conditions in a hyper-eutrophic fishpond. Biogeosciences 2023; 20: 4273-4288 "
            "(Zenodo doi:10.5281/zenodo.7524355)."
        ),
    )

    # (ii-b) Czech Republic South Bohemia 6 semi-intensive carp ponds (Rutegwa et al. 2019) -> diffusive_only!
    rut = df_cand[df_cand["doi"] == "10.3354/aei00296"].copy()
    assert len(rut) == 2
    for _, r in rut.iterrows():
        d = r.to_dict()
        d["flux_pathway"] = "diffusive_only"
        d["temp_source"] = "reported_in_situ_water_T_growing_season_mean"
        _append_site_rows(
            [d],
            province="South Bohemia (Vltava)",
            sampling_date="2017-07-01",
            aeration_status="unaerated",
            feeding_regime="fed",
            ref_code="Ref94_V4",
            ref_citation=(
                "Rutegwa M, Gebauer R, Vesely L, et al. Diffusive methane emissions from temperate "
                "semi-intensive carp ponds. Aquaculture Environment Interactions 2019; 11: 19-30."
            ),
        )

    # (iii) India Tamil Nadu Thanjavur Fish Ponds ONLY: TSFP1 & TSFP2 (EXCLUDE temple pond THKp1!)
    pan = df_cand[df_cand["doi"] == "10.1111/gcb.12575"].copy()
    pan_fish = pan[pan["site_id"].isin(["V4_IND_PAN14_TSFP1", "V4_IND_PAN14_TSFP2"])].copy()
    pan_temple = pan[pan["site_id"] == "V4_IND_PAN14_THKp1"].copy()
    assert pan_fish["site_id"].nunique() == 2 and len(pan_temple) == 1
    for site_key, grp in pan_fish.groupby("site_id"):
        recs = []
        for _, r in grp.iterrows():
            d = r.to_dict()
            d["flux_pathway"] = "total_chamber_flux" if d["gas_species"] == "CH4" else "diffusive_chamber"
            d["temp_source"] = "gridded_cmip6_baseline_MAT"
            recs.append(d)
        _append_site_rows(
            recs,
            province="Tamil Nadu (Thanjavur)",
            sampling_date="2012-06-01",
            aeration_status="unaerated",
            feeding_regime="extensive_natural_or_low_feed",
            ref_code="Ref95_V4",
            ref_citation=(
                "Panneer Selvam B, Natchimuthu S, Arunachalam L, Bastviken D. Methane and carbon dioxide "
                "emissions from inland waters in India - implications for large scale greenhouse gas balances. "
                "Global Change Biology 2014; 20: 3397-3407."
            ),
        )

    # (iv) Vietnam Bac Lieu brackish shrimp nursery ponds (Tran et al. 2024: Lb-N & HDPE-N)
    vnm = df_cand[df_cand["doi"] == "10.1016/j.heliyon.2024.e35759"].copy()
    assert vnm["site_id"].nunique() == 2
    for site_key, grp in vnm.groupby("site_id"):
        recs = []
        for _, r in grp.iterrows():
            d = r.to_dict()
            d["flux_pathway"] = "total_chamber_flux"
            d["temp_source"] = "reported_study_temp_midpoint"
            recs.append(d)
        _append_site_rows(
            recs,
            province="Bac Lieu (Mekong Delta)",
            sampling_date="2022-04-01",
            aeration_status="aerated",
            feeding_regime="fed",
            ref_code="Ref96_V4",
            ref_citation=(
                "Tran TN, et al. Methane and nitrous oxide emissions in the rice-shrimp rotation system "
                "of the Vietnamese Mekong Delta (Table 1 dedicated shrimp nursery ponds). Heliyon 2024; 10: e35759."
            ),
        )

    df_v2 = pd.concat([df_v1_kept, pd.DataFrame(new_rows)], ignore_index=True)
    df_v2.to_csv(MASTER_V2_CSV, index=False)
    sha_v2 = compute_sha256(MASTER_V2_CSV)
    MASTER_V2_SHA.write_text(f"{sha_v2}  {MASTER_V2_CSV.name}\n", encoding="utf-8")

    # Verify v1 remained 100% untouched!
    assert compute_sha256(MASTER_V1_CSV) == sha_v1_before, "CRITICAL: v1 master CSV was modified!"

    # -------------------------------------------------------------------------
    # 2. Archive Agricultural / Pastoral Farm Ponds separately (188 sites)
    # -------------------------------------------------------------------------
    farm_dois = [
        "10.1111/gcb.16237",           # Australia Malerba 2022 (63)
        "10.1111/gcb.14477",           # Australia Ollivier 2019 (12)
        "10.5194/hess-22-5281-2018",   # Australia Grinham 2018 (12)
        "10.5194/bg-16-4211-2019",     # Canada Webb 2019 dugouts (101)
    ]
    df_farm = df_cand[df_cand["doi"].isin(farm_dois)].copy().reset_index(drop=True)
    df_farm["ecosystem_boundary_class"] = np.where(
        df_farm["country"] == "Australia",
        "pastoral_agricultural_farm_dam_unfed",
        "prairie_snowmelt_agricultural_dugout_unfed",
    )
    assert df_farm["site_id"].nunique() == 188, f"Expected 188 farm pond sites, got {df_farm['site_id'].nunique()}"
    df_farm.to_csv(SUPP_FARM_PONDS_CSV, index=False)

    # -------------------------------------------------------------------------
    # 3. Append non-aquaculture exclusions idempotently to data_exclusion_log.csv
    # -------------------------------------------------------------------------
    df_exc_log = pd.read_csv(EXCLUSION_LOG_CSV)
    existing_ids = set(df_exc_log["raw_site_id"].astype(str))
    v4_exclusions: list[dict[str, Any]] = []

    # Helper to extract gas values for exclusion log columns (mg m-2 h-1 / ug m-2 h-1)
    def _add_exc(
        raw_id: str,
        disp: str,
        reason: str,
        country: str,
        province: str,
        raw_sys: str,
        raw_sal: str,
        raw_sp: str,
        lat: float,
        lon: float,
        co2_h: float | str,
        ch4_h: float | str,
        n2o_ugh: float | str,
        ref_code: str,
        citation: str,
    ) -> None:
        if raw_id in existing_ids:
            return
        v4_exclusions.append(
            {
                "raw_site_id": raw_id,
                "disposition_code": disp,
                "exclusion_or_separation_reason": reason,
                "country": country,
                "province": province,
                "raw_system": raw_sys,
                "raw_salinity": raw_sal,
                "raw_species": raw_sp,
                "latitude": lat,
                "longitude": lon,
                "raw_co2_mg_m2_h": co2_h,
                "raw_ch4_mg_m2_h": ch4_h,
                "raw_n2o_ug_m2_h": n2o_ugh,
                "reference_code": ref_code,
                "reference_citation": citation,
            }
        )

    # India temple pond THKp1
    r_thk = pan_temple.iloc[0]
    _add_exc(
        "V4_IND_PAN14_THKp1",
        "E2_NON_AQUACULTURE_WATERBODY",
        "Temple pond (THKp1, Thanjavur, India; Panneer Selvam et al., 2014), not aquaculture fishpond; excluded per V4.1b human audit ruling",
        "India",
        "Tamil Nadu (Thanjavur)",
        "Temple pond",
        "Freshwater",
        "None",
        float(r_thk["lat"]),
        float(r_thk["lon"]),
        "",
        round(float(r_thk["converted_flux_mg_m2_d"]) / 24.0, 6),
        "",
        "Ref95_V4",
        "Panneer Selvam B, Natchimuthu S, Arunachalam L, Bastviken D. Global Change Biology 2014; 20: 3397-3407 (doi:10.1111/gcb.12575).",
    )

    # Denmark 3 open-land ponds (Martinsen et al. 2024)
    dnk = df_cand[df_cand["doi"] == "10.1007/s10533-024-01124-4"]
    for sid, grp in dnk.groupby("site_id"):
        ch4_d = grp[grp["gas_species"] == "CH4"]["converted_flux_mg_m2_d"]
        co2_d = grp[grp["gas_species"] == "CO2"]["converted_flux_mg_m2_d"]
        _add_exc(
            str(sid),
            "E2_NON_AQUACULTURE_WATERBODY",
            "Natural/agricultural open-land landscape pond in Zealand, Denmark (Martinsen et al., 2024), not stocked aquaculture pond; excluded per V4.1b audit",
            "Denmark",
            "Zealand",
            "Open-land landscape pond",
            "Freshwater",
            "None",
            float(grp["lat"].iloc[0]),
            float(grp["lon"].iloc[0]),
            round(float(co2_d.iloc[0]) / 24.0, 6) if len(co2_d) else "",
            round(float(ch4_d.iloc[0]) / 24.0, 6) if len(ch4_d) else "",
            "",
            "Ref97_V4_Excl",
            "Martinsen KT, Peacock M, Audet J, et al. Hourly methane and carbon dioxide fluxes from temperate ponds. Biogeochemistry 2024; 167: 643-658 (doi:10.1007/s10533-024-01124-4).",
        )

    # Sweden 2 landscape/agricultural ponds (Peacock et al. 2021)
    swe = df_cand[df_cand["doi"] == "10.1111/gcb.15762"]
    for sid, grp in swe.groupby("site_id"):
        ch4_d = grp[grp["gas_species"] == "CH4"]["converted_flux_mg_m2_d"]
        co2_d = grp[grp["gas_species"] == "CO2"]["converted_flux_mg_m2_d"]
        _add_exc(
            str(sid),
            "E2_NON_AQUACULTURE_WATERBODY",
            "Small agricultural/landscape pond in Fembäcke, Uppsala, Sweden (Peacock et al., 2021), not aquaculture pond; excluded per V4.1b audit",
            "Sweden",
            "Uppsala (Fembäcke)",
            "Agricultural landscape pond",
            "Freshwater",
            "None",
            float(grp["lat"].iloc[0]),
            float(grp["lon"].iloc[0]),
            round(float(co2_d.iloc[0]) / 24.0, 6) if len(co2_d) else "",
            round(float(ch4_d.iloc[0]) / 24.0, 6) if len(ch4_d) else "",
            "",
            "Ref98_V4_Excl",
            "Peacock M, Audet J, Bastviken D, et al. Small artificial waterbodies are widespread and persistent emitters of methane and carbon dioxide. Global Change Biology 2021; 27: 5109-5123 (doi:10.1111/gcb.15762).",
        )

    # Vietnam rice-shrimp rotation grow-out plots (Tran et al. 2024 Table 2)
    _add_exc(
        "V4_VNM_TRA24_IGO_CGO_ROTATION",
        "A1_SEPARATED_RICE_AQUACULTURE_COCULTURE",
        "Rice-shrimp rotation grow-out paddy platform plots (IGo/CGo, Bac Lieu, Vietnam; Tran et al., 2024 Table 2); separated from open-water aquaculture pond master table",
        "Vietnam",
        "Bac Lieu",
        "Rice-Shrimp rotation",
        "Brackish",
        "Shrimp",
        9.545,
        105.455,
        "",
        13.175,
        7.445,
        "Ref96_V4",
        "Tran TN, et al. Heliyon 2024; 10: e35759 (doi:10.1016/j.heliyon.2024.e35759).",
    )

    # Superseded single-row Rio summary AQ_0188 replaced by 52 individual Brazil ponds
    _add_exc(
        "V4_REPLACED_AQ_0188",
        "E5_SUPERSEDED_BY_DISAGGREGATED_PRIMARY_DATA",
        "Single-row Rio centroid summary (AQ_0188, Vroom et al. 2023) replaced in master_aquaculture_flux_v2.csv by 52 individual freshwater fishponds from DANS 10.17026/dans-zhf-zx7m",
        "Brazil",
        "Rio de Janeiro",
        "Freshwater fishponds summary",
        "Freshwater",
        "Fish",
        -22.908333,
        -43.196389,
        "",
        5.583333,
        "",
        "Ref90",
        "Vroom RJE, Kosten S, Almeida RM, et al. Frontiers in Water 2023; 5: 1256799 (doi:10.3389/frwa.2023.1256799).",
    )

    if v4_exclusions:
        df_exc_updated = pd.concat([df_exc_log, pd.DataFrame(v4_exclusions)], ignore_index=True)
        df_exc_updated.to_csv(EXCLUSION_LOG_CSV, index=False)
    else:
        df_exc_updated = df_exc_log

    # -------------------------------------------------------------------------
    # 4. Three-tier Trophic Flux Comparison + Pathway-Controlled E20 Check
    # -------------------------------------------------------------------------
    df_rice = pd.read_csv(RICE_COCULTURE_CSV) if RICE_COCULTURE_CSV.exists() else pd.DataFrame()
    cal_v1 = fit_pathway_controlled_e20(df_v1_base)
    cal_v2 = fit_pathway_controlled_e20(df_v2)

    ch4_aqua_v2 = df_v2[df_v2["gas_species"] == "CH4"]["flux_mg_m2_d"]
    ch4_aqua_v2_tot = df_v2[(df_v2["gas_species"] == "CH4") & (df_v2["flux_pathway"] != "diffusive_only")]["flux_mg_m2_d"]
    ch4_farm = df_farm[df_farm["gas_species"] == "CH4"]["converted_flux_mg_m2_d"]
    rice_ch4_col = [c for c in df_rice.columns if "ch4" in c.lower()]
    if len(df_rice) and rice_ch4_col:
        # supplementary_rice_aquaculture_coculture.csv stores raw_ch4_mg_m2_h or flux_mg_m2_d
        col_r = rice_ch4_col[0]
        vals_r = pd.to_numeric(df_rice[col_r], errors="coerce").dropna()
        ch4_rice_mg_d = vals_r * 24.0 if "h" in col_r.lower() else vals_r
    else:
        ch4_rice_mg_d = pd.Series(dtype=float)

    trophic_comparison = {
        "tier1_dedicated_aquaculture_ponds_v2_all": {
            "n_ch4": int(len(ch4_aqua_v2)),
            "median_mg_m2_d": round(float(ch4_aqua_v2.median()), 2),
            "mean_mg_m2_d": round(float(ch4_aqua_v2.mean()), 2),
        },
        "tier1_dedicated_aquaculture_ponds_v2_total_pathway_only": {
            "n_ch4": int(len(ch4_aqua_v2_tot)),
            "median_mg_m2_d": round(float(ch4_aqua_v2_tot.median()), 2),
            "mean_mg_m2_d": round(float(ch4_aqua_v2_tot.mean()), 2),
        },
        "tier2_rice_aquaculture_coculture": {
            "n_ch4": int(len(ch4_rice_mg_d)),
            "median_mg_m2_d": round(float(ch4_rice_mg_d.median()), 2) if len(ch4_rice_mg_d) else None,
            "mean_mg_m2_d": round(float(ch4_rice_mg_d.mean()), 2) if len(ch4_rice_mg_d) else None,
        },
        "tier3_unfed_agricultural_farm_ponds_AUS_CAN": {
            "n_sites": int(df_farm["site_id"].nunique()),
            "n_ch4": int(len(ch4_farm)),
            "median_mg_m2_d": round(float(ch4_farm.median()), 2),
            "mean_mg_m2_d": round(float(ch4_farm.mean()), 2),
        },
    }

    # -------------------------------------------------------------------------
    # 5. Re-run Meyer & Pebesma (2021) AOA Diagnostics: v1 (118) vs v2 (176)
    #    Evaluate on unique (0.25 deg cell x salinity) climate clusters (preventing
    #    multi-pond farm pseudoreplication from collapsing Q75+1.5*IQR) and also
    #    record unclustered raw-site sensitivity for complete transparency.
    # -------------------------------------------------------------------------
    aoa_v1 = compute_aoa_diagnostics(df_v1, ds_g, ds_o, ds_t, ds_met, deduplicate_grid_clusters=True)
    aoa_v2 = compute_aoa_diagnostics(df_v2, ds_g, ds_o, ds_t, ds_met, deduplicate_grid_clusters=True)
    aoa_v1_raw = compute_aoa_diagnostics(df_v1, ds_g, ds_o, ds_t, ds_met, deduplicate_grid_clusters=False)
    aoa_v2_raw = compute_aoa_diagnostics(df_v2, ds_g, ds_o, ds_t, ds_met, deduplicate_grid_clusters=False)
    # Also compute strictly monotonic apples-to-apples fixed-metric AOA expansion
    # (evaluating v2 training support in the exact v1 standardized climate-salinity metric space
    # and v1 DI_thresh so dense single-farm clusters cannot artificially shrink Q75 + 1.5*IQR).
    from scipy.spatial.distance import cdist
    from sklearn.linear_model import Ridge

    def _extract_env(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = df_in.drop_duplicates("site_row_id").copy().reset_index(drop=True)
        sl = s["latitude"].to_numpy(dtype=float)
        so = s["longitude"].to_numpy(dtype=float)
        il = np.argmin(np.abs(lats[:, None] - sl[None, :]), axis=0)
        io = np.argmin(np.abs(lons[:, None] - so[None, :]), axis=0)
        sm = mat_grid[il, io].astype(float)
        sp = map_grid[il, io].astype(float)
        sm[~np.isfinite(sm)] = s["water_temp_c"].to_numpy(dtype=float)[~np.isfinite(sm)]
        sp[~np.isfinite(sp)] = pd.to_numeric(s["reported_map_mm"], errors="coerce").fillna(1250.0).to_numpy(dtype=float)[~np.isfinite(sp)]
        ss = (s["water_salinity_class"] == "marine_brackish").astype(float).to_numpy()
        return np.column_stack([sm, sp, ss]), sl, so

    X1, sl1, so1 = _extract_env(df_v1)
    X2, _, _ = _extract_env(df_v2)
    mu1, sd1 = X1.mean(axis=0), X1.std(axis=0, ddof=1)
    c1 = df_v1[(df_v1["gas_species"] == "CH4") & (df_v1["flux_mg_m2_d"] > 0)]
    il1 = np.argmin(np.abs(lats[:, None] - c1["latitude"].to_numpy(dtype=float)[None, :]), axis=0)
    io1 = np.argmin(np.abs(lons[:, None] - c1["longitude"].to_numpy(dtype=float)[None, :]), axis=0)
    Xc1 = np.column_stack([mat_grid[il1, io1], map_grid[il1, io1], (c1["water_salinity_class"] == "marine_brackish").astype(float)])
    w1 = np.abs(Ridge(alpha=3.0).fit((Xc1 - mu1) / sd1, np.log10(c1["flux_mg_m2_d"].to_numpy(dtype=float))).coef_)
    w1 = w1 / w1.mean()
    Z1 = ((X1 - mu1) / sd1) * w1[None, :]
    Z2 = ((X2 - mu1) / sd1) * w1[None, :]
    D1 = cdist(Z1, Z1)
    d_bar1 = float(D1[np.triu_indices(len(Z1), k=1)].mean())
    blk1 = np.floor(sl1 / 5.0) * 100.0 + np.floor(so1 / 5.0)
    di_tr1 = np.array([float(np.min(np.where(blk1 == blk1[i], np.inf, D1[i]))) / d_bar1 for i in range(len(Z1))])
    q25_1, q75_1 = np.percentile(di_tr1, [25.0, 75.0])
    di_th1 = float(di_tr1[di_tr1 <= q75_1 + 1.5 * (q75_1 - q25_1)].max())

    pa_g = ds_g["pond_area_km2"].values
    pf_g = ds_g["pond_fraction_freshwater"].values
    pm_g = ds_g["pond_fraction_marine_brackish"].values
    pt_g = np.maximum(pf_g + pm_g, 1e-12)
    af_g, am_g = pa_g * (pf_g / pt_g), pa_g * (pm_g / pt_g)
    ch4_g = ds_o["baseline_fc_ch4_gg_yr"].values
    val_g = (pa_g >= 0.01) & np.isfinite(mat_grid) & np.isfinite(map_grid)
    idx_g = np.flatnonzero(val_g)
    tv_g, pv_g = mat_grid.ravel()[idx_g], map_grid.ravel()[idx_g]
    Zf_g = ((np.column_stack([tv_g, pv_g, np.zeros_like(tv_g)]) - mu1) / sd1) * w1[None, :]
    Zm_g = ((np.column_stack([tv_g, pv_g, np.ones_like(tv_g)]) - mu1) / sd1) * w1[None, :]
    af_v, am_v, ch4_v = af_g.ravel()[idx_g], am_g.ravel()[idx_g], ch4_g.ravel()[idx_g]
    wf_v = (104.2 * af_v) / np.maximum(104.2 * af_v + 9.2 * am_v, 1e-12)
    cf_v, cm_v = ch4_v * wf_v, ch4_v * (1.0 - wf_v)
    lat2d_g, lon2d_g = np.meshgrid(lats, lons, indexing="ij")
    la_v, lo_v, cid_v = lat2d_g.ravel()[idx_g], lon2d_g.ravel()[idx_g], ds_g["dominant_continent_id"].values.ravel()[idx_g]
    reg_masks_g = {
        "Global": np.ones(len(idx_g), dtype=bool),
        "Asia": cid_v == 2,
        "East Asia": (la_v >= 18.0) & (la_v <= 50.0) & (lo_v >= 98.0) & (lo_v <= 145.0),
        "South Asia": (la_v >= 6.0) & (la_v <= 34.0) & (lo_v >= 66.0) & (lo_v <= 96.0),
        "Southeast Asia": (la_v >= -11.0) & (la_v <= 24.0) & (lo_v >= 92.0) & (lo_v <= 141.0) & ~((la_v >= 18.0) & (lo_v >= 108.0)),
        "Africa": cid_v == 1,
        "Latin America": (cid_v == 6) | ((la_v >= 5.0) & (la_v <= 25.0) & (lo_v >= -115.0) & (lo_v <= -60.0)),
        "Europe": cid_v == 3,
        "North America": (cid_v == 4) & (la_v > 25.0),
    }
    in1_f = cdist(Zf_g, Z1).min(axis=1) / d_bar1 <= di_th1
    in1_m = cdist(Zm_g, Z1).min(axis=1) / d_bar1 <= di_th1
    in2_f = cdist(Zf_g, Z2).min(axis=1) / d_bar1 <= di_th1
    in2_m = cdist(Zm_g, Z2).min(axis=1) / d_bar1 <= di_th1
    fixed_metric_aoa_rows = []
    for rname, m in reg_masks_g.items():
        at = float(af_v[m].sum() + am_v[m].sum())
        ct = float(ch4_v[m].sum())
        a1 = 100.0 * float(af_v[m & in1_f].sum() + am_v[m & in1_m].sum()) / max(at, 1e-9)
        a2 = 100.0 * float(af_v[m & in2_f].sum() + am_v[m & in2_m].sum()) / max(at, 1e-9)
        c1p = 100.0 * float(cf_v[m & in1_f].sum() + cm_v[m & in1_m].sum()) / max(ct, 1e-9)
        c2p = 100.0 * float(cf_v[m & in2_f].sum() + cm_v[m & in2_m].sum()) / max(ct, 1e-9)
        fixed_metric_aoa_rows.append(
            {
                "region": rname,
                "pond_area_km2": round(at, 1),
                "v1_area_aoa_pct": round(a1, 1),
                "v2_area_aoa_pct": round(a2, 1),
                "delta_area_aoa_pp": round(a2 - a1, 1),
                "v1_ch4_aoa_pct": round(c1p, 1),
                "v2_ch4_aoa_pct": round(c2p, 1),
                "delta_ch4_aoa_pp": round(c2p - c1p, 1),
            }
        )

    for ds in (ds_t, ds_met, ds_g, ds_o):
        ds.close()

    reg_v1 = {r["region"]: r for r in aoa_v1["regional_table"]}
    reg_v2 = {r["region"]: r for r in aoa_v2["regional_table"]}
    aoa_delta_rows = []
    for rname in reg_v1:
        r1, r2 = reg_v1[rname], reg_v2[rname]
        aoa_delta_rows.append(
            {
                "region": rname,
                "pond_area_km2": r2["pond_area_km2"],
                "v1_area_aoa_pct": r1["area_inside_aoa_pct"],
                "v2_area_aoa_pct": r2["area_inside_aoa_pct"],
                "delta_area_aoa_pp": round(r2["area_inside_aoa_pct"] - r1["area_inside_aoa_pct"], 1),
                "v1_ch4_aoa_pct": r1["ch4_inside_aoa_pct"],
                "v2_ch4_aoa_pct": r2["ch4_inside_aoa_pct"],
                "delta_ch4_aoa_pp": round(r2["ch4_inside_aoa_pct"] - r1["ch4_inside_aoa_pct"], 1),
            }
        )

    diag = {
        "master_v1_sites": int(df_v1["site_row_id"].nunique()),
        "master_v1_rows": int(len(df_v1)),
        "master_v1_sha256_preserved": sha_v1_before,
        "master_v2_sites": int(df_v2["site_row_id"].nunique()),
        "master_v2_rows": int(len(df_v2)),
        "master_v2_sha256": sha_v2,
        "master_v2_countries_sites": df_v2.groupby("country")["site_row_id"].nunique().sort_values(ascending=False).to_dict(),
        "master_v2_flux_pathways_ch4": df_v2[df_v2["gas_species"] == "CH4"]["flux_pathway"].value_counts().to_dict(),
        "supplementary_farm_ponds_sites": int(df_farm["site_id"].nunique()),
        "supplementary_farm_ponds_rows": int(len(df_farm)),
        "exclusion_log_total_rows": int(len(df_exc_updated)),
        "exclusion_log_added_v4_rows": len(v4_exclusions),
        "calibration_pathway_control_check": {"v1": cal_v1, "v2": cal_v2},
        "three_tier_trophic_ch4_comparison": trophic_comparison,
        "aoa_v1_summary": {
            "di_threshold": round(aoa_v1["di_threshold"], 4),
            "weights_mat_map_sal": aoa_v1["weights_mat_map_sal"],
            "global_area_aoa_pct": round(aoa_v1["global_area_inside_aoa_pct"], 2),
            "global_ch4_aoa_pct": round(aoa_v1["global_ch4_inside_aoa_pct"], 2),
        },
        "aoa_v2_summary": {
            "di_threshold": round(aoa_v2["di_threshold"], 4),
            "weights_mat_map_sal": aoa_v2["weights_mat_map_sal"],
            "global_area_aoa_pct": round(aoa_v2["global_area_inside_aoa_pct"], 2),
            "global_ch4_aoa_pct": round(aoa_v2["global_ch4_inside_aoa_pct"], 2),
        },
        "aoa_raw_unclustered_sensitivity": {
            "v1_di_thresh": round(aoa_v1_raw["di_threshold"], 4),
            "v2_di_thresh": round(aoa_v2_raw["di_threshold"], 4),
            "v1_area_aoa_pct": round(aoa_v1_raw["global_area_inside_aoa_pct"], 2),
            "v2_area_aoa_pct": round(aoa_v2_raw["global_area_inside_aoa_pct"], 2),
        },
        "aoa_fixed_v1_metric_expansion": {
            "di_threshold_v1": round(di_th1, 4),
            "weights_v1": [round(float(x), 3) for x in w1],
            "regional_jump": fixed_metric_aoa_rows,
        },
        "aoa_v1_vs_v2_regional_jump": aoa_delta_rows,
    }
    OUT_DIAG_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIAG_JSON.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 88)
    print("PHASE V4.1b — STRICT ECOLOGICAL BOUNDARY MERGE, SHA-256 LOCK & AOA COVERAGE JUMP")
    print("=" * 88)
    print(f"v1 Master (untouched) : {diag['master_v1_sites']} sites | {diag['master_v1_rows']} rows | SHA256={sha_v1_before[:16]}...")
    print(f"v2 Master (locked)    : {diag['master_v2_sites']} sites | {diag['master_v2_rows']} rows | SHA256={sha_v2[:16]}...")
    print(f"Farm Ponds Archive    : {diag['supplementary_farm_ponds_sites']} sites | {diag['supplementary_farm_ponds_rows']} rows -> {SUPP_FARM_PONDS_CSV}")
    print(f"Exclusion Log Updated : {diag['exclusion_log_total_rows']} total rows (+{diag['exclusion_log_added_v4_rows']} V4.1b rows)")
    print("\n--- v2 Master Site Count by Country ---")
    for c, n in diag["master_v2_countries_sites"].items():
        print(f"  {c:<16s}: {n:3d} sites")
    print("\n--- CH4 Flux Pathway Control Check (mg CH4 m-2 d-1) ---")
    print("  v1 baseline               :", cal_v1["unadjusted"])
    print("  v2 unadjusted             :", cal_v2["unadjusted"])
    print("  v2 pathway-controlled     :", cal_v2["pathway_controlled_total_flux"])
    print("\n--- 3-Tier Trophic CH4 Comparison (mg CH4 m-2 d-1) ---")
    for k, v in trophic_comparison.items():
        print(f"  {k:<55s}: {v}")
    print("\n--- Meyer & Pebesma (2021) AOA Coverage Jump (v1 -> v2) ---")
    print(
        f"  DI_thresh: {aoa_v1['di_threshold']:.3f} -> {aoa_v2['di_threshold']:.3f} | "
        f"Global Area AOA: {aoa_v1['global_area_inside_aoa_pct']:.1f}% -> {aoa_v2['global_area_inside_aoa_pct']:.1f}% "
        f"({aoa_v2['global_area_inside_aoa_pct'] - aoa_v1['global_area_inside_aoa_pct']:+.1f} pp) | "
        f"Global CH4 AOA: {aoa_v1['global_ch4_inside_aoa_pct']:.1f}% -> {aoa_v2['global_ch4_inside_aoa_pct']:.1f}% "
        f"({aoa_v2['global_ch4_inside_aoa_pct'] - aoa_v1['global_ch4_inside_aoa_pct']:+.1f} pp)"
    )
    print(pd.DataFrame(aoa_delta_rows).to_string(index=False))
    print("=" * 88)


if __name__ == "__main__":
    main()
