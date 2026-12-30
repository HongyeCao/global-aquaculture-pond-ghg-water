"""Meyer & Pebesma (2021) Area of Applicability (AOA) & Dissimilarity Index (DI) Diagnostics.

Computes the empirical Area of Applicability (AOA) in standardized, importance-weighted
climate-salinity covariate space (mean annual temperature, mean annual precipitation,
salinity class) across all active 0.25-deg GHCIP pond cells relative to the 118 audited
field sites, matching the 5-deg spatial block cross-validation structure of the upscaling model.

Reference:
  Meyer, H. & Pebesma, E. Predicting into unknown space? Estimating the area of
  applicability of spatial prediction models. Methods Ecol. Evol. 12, 1620-1633 (2021).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
import xarray as xr

MIN_POND_KM2 = 0.01


def compute_aoa_diagnostics(
    df_master: pd.DataFrame,
    ds_ghcip: xr.Dataset,
    ds_grid: xr.Dataset,
    ds_temp: xr.Dataset,
    ds_met: xr.Dataset,
    deduplicate_grid_clusters: bool = False,
) -> dict:
    """Compute Meyer & Pebesma (2021) DI, AOA threshold, gridded AOA mask and regional summaries.
    When `deduplicate_grid_clusters=True`, collapses multi-pond farms occupying the same
    (0.25 deg grid cell x salinity class) into 1 environmental training node so intense
    single-farm campaigns (e.g., 52 ponds in 2 farms) do not artificially collapse the
    training DI whisker threshold (`Q75 + 1.5*IQR`).
    """
    sites = df_master.drop_duplicates("site_row_id").copy().reset_index(drop=True)
    lats = ds_ghcip["lat"].values
    lons = ds_ghcip["lon"].values

    with np.errstate(all="ignore"):
        mat_grid = np.nanmean(ds_temp["tas_baseline"].values, axis=0)
    map_grid = np.nansum(ds_met["prec_mm_mo"].values, axis=0)

    if deduplicate_grid_clusters:
        sites["_ilat"] = np.argmin(np.abs(lats[:, None] - sites["latitude"].to_numpy(dtype=float)[None, :]), axis=0)
        sites["_ilon"] = np.argmin(np.abs(lons[:, None] - sites["longitude"].to_numpy(dtype=float)[None, :]), axis=0)
        sites = sites.drop_duplicates(["_ilat", "_ilon", "water_salinity_class"]).reset_index(drop=True)

    # Extract gridded predictors at the 118 site coordinates for scale consistency
    s_lat = sites["latitude"].to_numpy(dtype=float)
    s_lon = sites["longitude"].to_numpy(dtype=float)
    ilat = np.argmin(np.abs(lats[:, None] - s_lat[None, :]), axis=0)
    ilon = np.argmin(np.abs(lons[:, None] - s_lon[None, :]), axis=0)
    s_mat = mat_grid[ilat, ilon].astype(float)
    s_map = map_grid[ilat, ilon].astype(float)
    bad_mat = ~np.isfinite(s_mat)
    bad_map = ~np.isfinite(s_map)
    if bad_mat.any():
        s_mat[bad_mat] = sites["water_temp_c"].to_numpy(dtype=float)[bad_mat]
    if bad_map.any():
        s_map[bad_map] = pd.to_numeric(sites["reported_map_mm"], errors="coerce").fillna(1250.0).to_numpy(dtype=float)[bad_map]
    s_sal = (sites["water_salinity_class"] == "marine_brackish").astype(float).to_numpy()

    X_tr = np.column_stack([s_mat, s_map, s_sal])
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0, ddof=1)
    Z_tr_raw = (X_tr - mu) / sd

    # Derive model importance weights from standardized log10(CH4) Ridge regression on (MAT, MAP, salinity)
    ch4 = df_master[(df_master["gas_species"] == "CH4") & (df_master["flux_mg_m2_d"] > 0)].copy()
    ci_lat = np.argmin(np.abs(lats[:, None] - ch4["latitude"].to_numpy(dtype=float)[None, :]), axis=0)
    ci_lon = np.argmin(np.abs(lons[:, None] - ch4["longitude"].to_numpy(dtype=float)[None, :]), axis=0)
    X_c = np.column_stack([
        mat_grid[ci_lat, ci_lon],
        map_grid[ci_lat, ci_lon],
        (ch4["water_salinity_class"] == "marine_brackish").astype(float).to_numpy(),
    ])
    Z_c = (X_c - mu) / sd
    mdl = Ridge(alpha=3.0).fit(Z_c, np.log10(ch4["flux_mg_m2_d"].to_numpy(dtype=float)))
    w_imp = np.abs(mdl.coef_)
    w_imp = w_imp / w_imp.mean()

    def _eval_with_weights(w: np.ndarray) -> dict:
        Z_tr = Z_tr_raw * w[None, :]
        D_tr = cdist(Z_tr, Z_tr, metric="euclidean")
        n_tr = len(Z_tr)
        d_bar = float(D_tr[np.triu_indices(n_tr, k=1)].mean())

        # Training DI matching the 5-deg spatial block CV fold structure (Meyer & Pebesma 2021)
        blocks = np.floor(s_lat / 5.0) * 100.0 + np.floor(s_lon / 5.0)
        di_train = np.array([
            float(np.min(np.where(blocks == blocks[i], np.inf, D_tr[i]))) / d_bar
            for i in range(n_tr)
        ])
        q25, q75 = np.percentile(di_train, [25.0, 75.0])
        whisker = float(q75 + 1.5 * (q75 - q25))
        di_thresh = float(di_train[di_train <= whisker].max())

        pa = ds_ghcip["pond_area_km2"].values
        pf = ds_ghcip["pond_fraction_freshwater"].values
        pm = ds_ghcip["pond_fraction_marine_brackish"].values
        pt = np.maximum(pf + pm, 1e-12)
        af = pa * (pf / pt)
        am = pa * (pm / pt)
        ch4_g = ds_grid["baseline_fc_ch4_gg_yr"].values
        valid = (pa >= MIN_POND_KM2) & np.isfinite(mat_grid) & np.isfinite(map_grid)
        idx = np.flatnonzero(valid)

        t_v = mat_grid.ravel()[idx]
        p_v = map_grid.ravel()[idx]
        Z_f = ((np.column_stack([t_v, p_v, np.zeros_like(t_v)]) - mu) / sd) * w[None, :]
        Z_m = ((np.column_stack([t_v, p_v, np.ones_like(t_v)]) - mu) / sd) * w[None, :]
        di_f = cdist(Z_f, Z_tr, metric="euclidean").min(axis=1) / d_bar
        di_m = cdist(Z_m, Z_tr, metric="euclidean").min(axis=1) / d_bar
        in_f = di_f <= di_thresh
        in_m = di_m <= di_thresh

        af_v = af.ravel()[idx]
        am_v = am.ravel()[idx]
        ch4_v = ch4_g.ravel()[idx]
        # Partition cell CH4 proportionally by calibrated freshwater/marine areal intensity ratio (104.2 : 9.2)
        w_ch4_f = (104.2 * af_v) / np.maximum(104.2 * af_v + 9.2 * am_v, 1e-12)
        ch4_f = ch4_v * w_ch4_f
        ch4_m = ch4_v * (1.0 - w_ch4_f)

        area_tot = float(af_v.sum() + am_v.sum())
        area_in = float(af_v[in_f].sum() + am_v[in_m].sum())
        ch4_tot = float(ch4_v.sum())
        ch4_in = float(ch4_f[in_f].sum() + ch4_m[in_m].sum())

        # Area-weighted cell-level DI and binary AOA map (dominant salinity or area-weighted DI)
        di_cell = (af_v * di_f + am_v * di_m) / np.maximum(af_v + am_v, 1e-12)
        aoa_frac_cell = (af_v * in_f.astype(float) + am_v * in_m.astype(float)) / np.maximum(af_v + am_v, 1e-12)
        di_grid = np.full(pa.shape, np.nan, dtype=np.float32)
        aoa_grid = np.full(pa.shape, np.nan, dtype=np.float32)
        di_grid.ravel()[idx] = di_cell
        aoa_grid.ravel()[idx] = (aoa_frac_cell >= 0.5).astype(np.float32)

        # Regional breakdowns
        lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
        la_v = lat2d.ravel()[idx]
        lo_v = lon2d.ravel()[idx]
        c_id = ds_ghcip["dominant_continent_id"].values.ravel()[idx]

        reg_masks = {
            "Global": np.ones(len(idx), dtype=bool),
            "Asia": c_id == 2,
            "East Asia": (la_v >= 18.0) & (la_v <= 50.0) & (lo_v >= 98.0) & (lo_v <= 145.0),
            "South Asia": (la_v >= 6.0) & (la_v <= 34.0) & (lo_v >= 66.0) & (lo_v <= 96.0),
            "Southeast Asia": (la_v >= -11.0) & (la_v <= 24.0) & (lo_v >= 92.0) & (lo_v <= 141.0) & ~((la_v >= 18.0) & (lo_v >= 108.0)),
            "Africa": c_id == 1,
            "Latin America": (c_id == 6) | ((la_v >= 5.0) & (la_v <= 25.0) & (lo_v >= -115.0) & (lo_v <= -60.0)),
            "Europe": c_id == 3,
            "North America": (c_id == 4) & (la_v > 25.0),
        }
        reg_rows = []
        for rname, m in reg_masks.items():
            a_t = float(af_v[m].sum() + am_v[m].sum())
            a_i = float(af_v[m & in_f].sum() + am_v[m & in_m].sum())
            c_t = float(ch4_v[m].sum())
            c_i = float(ch4_f[m & in_f].sum() + ch4_m[m & in_m].sum())
            reg_rows.append({
                "region": rname,
                "pond_area_km2": round(a_t, 1),
                "area_inside_aoa_pct": round(100.0 * a_i / max(a_t, 1e-9), 1),
                "area_outside_aoa_pct": round(100.0 * (1.0 - a_i / max(a_t, 1e-9)), 1),
                "baseline_ch4_tg_yr": round(c_t * 1e-3, 3),
                "ch4_inside_aoa_pct": round(100.0 * c_i / max(c_t, 1e-9), 1),
                "ch4_outside_aoa_pct": round(100.0 * (1.0 - c_i / max(c_t, 1e-9)), 1),
            })

        return {
            "d_bar": d_bar,
            "di_threshold": di_thresh,
            "global_area_inside_aoa_pct": 100.0 * area_in / max(area_tot, 1e-9),
            "global_ch4_inside_aoa_pct": 100.0 * ch4_in / max(ch4_tot, 1e-9),
            "di_grid": di_grid,
            "aoa_grid": aoa_grid,
            "regional_table": reg_rows,
        }

    weighted = _eval_with_weights(w_imp)
    unweighted = _eval_with_weights(np.ones(3, dtype=float))
    weighted["weights_mat_map_sal"] = [round(float(x), 3) for x in w_imp]
    weighted["unweighted_di_threshold"] = unweighted["di_threshold"]
    weighted["unweighted_area_inside_aoa_pct"] = unweighted["global_area_inside_aoa_pct"]
    weighted["unweighted_ch4_inside_aoa_pct"] = unweighted["global_ch4_inside_aoa_pct"]
    return weighted


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Meyer & Pebesma (2021) AOA diagnostics")
    parser.add_argument(
        "--master",
        default="data/processed/master_aquaculture_flux.csv",
        help="Path to audited master aquaculture flux CSV (v1 or v2)",
    )
    parser.add_argument(
        "--dedup-clusters",
        action="store_true",
        help="Deduplicate multi-pond farms to unique (0.25 deg cell x salinity) training clusters",
    )
    args = parser.parse_args()
    df_m = pd.read_csv(args.master)
    ds_g = xr.open_dataset("data/processed/ghcip_global_pond_mask_0p25deg.nc")
    ds_o = xr.open_dataset("output/v2_flagship_gridded_outputs.nc")
    ds_t = xr.open_dataset("data/processed/cmip6_20model_tas_0p25deg.nc")
    ds_met = xr.open_dataset("data/processed/worldclim_meteo_0p25deg.nc")
    res = compute_aoa_diagnostics(df_m, ds_g, ds_o, ds_t, ds_met, deduplicate_grid_clusters=args.dedup_clusters)
    print(f"Master CSV: {args.master} (rows={len(df_m)}, unique_sites={df_m['site_row_id'].nunique()})")
    print(f"AOA DI_thresh={res['di_threshold']:.3f} (weights={res['weights_mat_map_sal']})")
    print(f"Global area inside AOA: {res['global_area_inside_aoa_pct']:.1f}% | CH4 inside AOA: {res['global_ch4_inside_aoa_pct']:.1f}%")
    print(f"Unweighted sensitivity: area={res['unweighted_area_inside_aoa_pct']:.1f}% | CH4={res['unweighted_ch4_inside_aoa_pct']:.1f}%")
    print(pd.DataFrame(res["regional_table"]).to_string(index=False))
    for ds in (ds_g, ds_o, ds_t, ds_met):
        ds.close()
