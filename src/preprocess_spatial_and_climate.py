"""Spatial and Climate Preprocessing for Stage 3:
1. Rasterize global LCAP Sentinel-2 aquaculture pond polygons (Zenodo 5643036) onto the exact
   0.25 deg x 0.25 deg spherical grid (720 x 1440, lat -89.875..89.875, lon -179.875..179.875)
   with exact equal-area conservation (ESRI:54034 -> spherical grid fractions).
2. Partition inland freshwater vs coastal marine/brackish pond fractions using an empirically
   calibrated logistic distance-to-coastline model validated against audited sites in
   master_aquaculture_flux.csv (without modifying master_aquaculture_flux.csv).
3. Align Bastviken & Johnson (2025, Zenodo 17193077) natural lake/reservoir waterbody masks and
   ice-free season lengths, and perform double-counting overlap deduction against small natural
   waterbodies.
4. Build gridded 2000-2019 monthly surface air temperature (CRU-TS 4.06 via WorldClim 2.1, 10m)
   and 20-model CMIP6 multi-SSP monthly temperature projections (SSP1-2.6, SSP2-4.5, SSP3-7.0,
   SSP5-8.5; 2021-2040, 2041-2060, 2061-2080, 2081-2100) conservatively regridded to 0.25 deg.
5. Generate an audit-safe sensitivity table backfilling gridded 2000-2019 MAT for the sites with
   temp_source == 'regional_climatology_proxy_pending_ERA5' in master_aquaculture_flux.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

import cartopy.io.shapereader as shpreader
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from requests.adapters import HTTPAdapter
import scipy.io as sio
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from shapely.geometry import box
from urllib3.util.retry import Retry
import xarray as xr

from src.units_and_physics import (
    compute_grid_area_m2,
    deduct_natural_small_waterbody_overlap,
)

# 20 CMIP6 models with complete 4-SSP coverage (SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5)
CMIP6_20_MODELS = [
    "ACCESS-CM2",
    "ACCESS-ESM1-5",
    "BCC-CSM2-MR",
    "CanESM5",
    "CMCC-ESM2",
    "CNRM-CM6-1",
    "CNRM-CM6-1-HR",
    "CNRM-ESM2-1",
    "EC-Earth3-Veg",
    "GISS-E2-1-G",
    "GISS-E2-1-H",
    "INM-CM4-8",
    "INM-CM5-0",
    "IPSL-CM6A-LR",
    "MIROC-ES2L",
    "MIROC6",
    "MPI-ESM1-2-HR",
    "MPI-ESM1-2-LR",
    "MRI-ESM2-0",
    "UKESM1-0-LL",
]

SSP_MAP = {
    "SSP1-2.6": "ssp126",
    "SSP2-4.5": "ssp245",
    "SSP3-7.0": "ssp370",
    "SSP5-8.5": "ssp585",
}

PERIOD_MAP = {
    "near_term": "2021-2040",
    "mid_century": "2041-2060",
    "late_century": "2061-2080",
    "end_century": "2081-2100",
}

CONTINENT_CODES = {
    "Africa": 1,
    "Asia": 2,
    "Europe": 3,
    "NorthAmerica": 4,
    "Oceania": 5,
    "SouthAmerica": 6,
}


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "NW-Aquaculture-GHG-Preprocess/1.0"})
    return session


def regrid_10m_to_0p25deg(arr_10m: np.ndarray) -> np.ndarray:
    """Exact area-conservative 3:2 regridding from 10-arcmin (1080x2160, N->S) to
    0.25 deg (720x1440, S->N ascending lat), nan-aware.

    Supports 2D (1080, 2160) or 3D (M, 1080, 2160) arrays.
    """
    is_2d = arr_10m.ndim == 2
    a = arr_10m[np.newaxis, :, :] if is_2d else arr_10m
    m, h, w = a.shape
    assert (h, w) == (1080, 2160), f"Unexpected 10m shape: {(h, w)}"

    # Replace invalid extreme nodata with NaN
    a = np.where(np.isfinite(a) & (a > -120.0) & (a < 80.0), a, np.nan).astype(np.float64)

    # 3 source cells [0,1,2] -> 2 target cells:
    # target 0 gets weights (2/3, 1/3, 0) on source (0, 1, 2)
    # target 1 gets weights (0, 1/3, 2/3) on source (0, 1, 2)
    # First along latitude (1080 -> 360 blocks of 3 -> 720)
    a3 = a.reshape(m, 360, 3, w)
    valid = np.isfinite(a3)
    a3z = np.where(valid, a3, 0.0)

    w0 = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0])[None, None, :, None]
    w1 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])[None, None, :, None]

    num0 = (a3z * w0).sum(axis=2)
    den0 = (valid * w0).sum(axis=2)
    t0 = np.where(den0 > 0, num0 / np.where(den0 > 0, den0, 1.0), np.nan)

    num1 = (a3z * w1).sum(axis=2)
    den1 = (valid * w1).sum(axis=2)
    t1 = np.where(den1 > 0, num1 / np.where(den1 > 0, den1, 1.0), np.nan)

    lat_regrid = np.empty((m, 720, w), dtype=np.float64)
    lat_regrid[:, 0::2, :] = t0
    lat_regrid[:, 1::2, :] = t1

    # Now along longitude (2160 -> 720 blocks of 3 -> 1440)
    b3 = lat_regrid.reshape(m, 720, 720, 3)
    v2 = np.isfinite(b3)
    b3z = np.where(v2, b3, 0.0)

    lw0 = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0])[None, None, None, :]
    lw1 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])[None, None, None, :]

    lnum0 = (b3z * lw0).sum(axis=3)
    lden0 = (v2 * lw0).sum(axis=3)
    lt0 = np.where(lden0 > 0, lnum0 / np.where(lden0 > 0, lden0, 1.0), np.nan)

    lnum1 = (b3z * lw1).sum(axis=3)
    lden1 = (v2 * lw1).sum(axis=3)
    lt1 = np.where(lden1 > 0, lnum1 / np.where(lden1 > 0, lden1, 1.0), np.nan)

    out = np.empty((m, 720, 1440), dtype=np.float32)
    out[:, :, 0::2] = lt0
    out[:, :, 1::2] = lt1

    # Flip latitude from North->South (+90..-90) to South->North (-89.875..+89.875)
    out = out[:, ::-1, :]
    return out[0] if is_2d else out


def fill_coastal_nans(arr: np.ndarray, max_dist_cells: int = 4) -> np.ndarray:
    """Fill NaN coastal/island pixels within max_dist_cells of valid land data."""
    is_2d = arr.ndim == 2
    a = arr[np.newaxis, :, :] if is_2d else arr.copy()
    valid_mask = np.isfinite(a[0])
    dist, indices = distance_transform_edt(~valid_mask, return_indices=True)
    fill_mask = (~valid_mask) & (dist <= max_dist_cells)
    for k in range(a.shape[0]):
        filled = a[k][indices[0], indices[1]]
        a[k] = np.where(fill_mask, filled, a[k])
    return a[0] if is_2d else a


def fit_salinity_distance_model(master_csv: Path, coast_3857: gpd.GeoDataFrame) -> dict:
    """Fit logistic regression P(marine_brackish | log1p(dist_coast_km)) on audited sites."""
    df = pd.read_csv(master_csv)
    sites = (
        df[["site_row_id", "latitude", "longitude", "water_salinity_class"]]
        .drop_duplicates("site_row_id")
        .reset_index(drop=True)
    )
    gsites = gpd.GeoDataFrame(
        sites, geometry=gpd.points_from_xy(sites.longitude, sites.latitude), crs="EPSG:4326"
    ).to_crs("EPSG:3857")

    sindex = coast_3857.sindex
    dists_km = np.empty(len(sites), dtype=np.float64)
    for i, geom in enumerate(gsites.geometry):
        nearest_idx = sindex.nearest(geom, return_all=False)[1][0]
        d_m = geom.distance(coast_3857.geometry.iloc[nearest_idx])
        dists_km[i] = (d_m / 1000.0) * np.cos(np.deg2rad(sites.loc[i, "latitude"]))

    x = np.log1p(dists_km)
    y = (sites["water_salinity_class"].str.lower() == "marine_brackish").astype(float).to_numpy()

    def nll(params: np.ndarray) -> float:
        b0, b1 = params
        z = np.clip(b0 + b1 * x, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Slight L2 regularization to stabilize slope
        return float(-np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)) + 1e-3 * b1**2)

    res = minimize(nll, x0=np.array([3.0, -1.5]), method="BFGS")
    b0, b1 = float(res.x[0]), float(res.x[1])
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(b0 + b1 * x, -30.0, 30.0)))
    acc = float(((p_hat >= 0.5) == (y == 1.0)).mean())

    # 5-fold cross-validated accuracy
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    folds = np.array_split(perm, 5)
    cv_correct = 0
    for f_idx in range(5):
        val_i = folds[f_idx]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != f_idx])
        x_tr, y_tr = x[tr_i], y[tr_i]

        def nll_cv(params: np.ndarray) -> float:
            z = np.clip(params[0] + params[1] * x_tr, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12)) + 1e-3 * params[1]**2)

        r_cv = minimize(nll_cv, x0=np.array([3.0, -1.5]), method="BFGS")
        p_val = 1.0 / (1.0 + np.exp(-np.clip(r_cv.x[0] + r_cv.x[1] * x[val_i], -30.0, 30.0)))
        cv_correct += int(((p_val >= 0.5) == (y[val_i] == 1.0)).sum())
    cv_acc = cv_correct / len(y)
    d50_km = float(np.expm1(-b0 / b1))

    return {
        "b0": b0,
        "b1": b1,
        "d50_km": round(d50_km, 2),
        "n_unique_sites": int(len(sites)),
        "in_sample_accuracy": round(acc, 4),
        "cv5_accuracy": round(cv_acc, 4),
        "marine_median_dist_km": round(float(np.median(dists_km[y == 1])), 2),
        "freshwater_median_dist_km": round(float(np.median(dists_km[y == 0])), 2),
    }


def build_lcap_pond_grid(
    lcap_zip: Path,
    bastviken_zip: Path,
    master_csv: Path,
    out_nc: Path,
    out_diag: Path,
) -> dict:
    """Rasterize LCAP shapefiles onto 0.25 deg spherical grid with coastal/inland partition
    and Bastviken & Johnson (2025) small-waterbody overlap deduction."""
    t0 = time.time()
    print("[PHASE A] Building 0.25 deg LCAP pond fraction & Bastviken alignment grid...")

    lats, lons, area_m2 = compute_grid_area_m2(res_deg=0.25)
    n_lat, n_lon = len(lats), len(lons)

    # Load 10m Natural Earth coastline
    coast_shp = shpreader.natural_earth(resolution="10m", category="physical", name="coastline")
    coast_3857 = gpd.read_file(coast_shp).to_crs("EPSG:3857")
    coast_sindex = coast_3857.sindex

    sal_model = fit_salinity_distance_model(master_csv, coast_3857)
    b0, b1 = sal_model["b0"], sal_model["b1"]
    print(
        f"  [SALINITY MODEL] P(marine|dist): b0={b0:.3f}, b1={b1:.3f}, d50={sal_model['d50_km']} km, "
        f"5-fold CV acc={sal_model['cv5_accuracy']*100:.1f}% (n={sal_model['n_unique_sites']} sites)"
    )

    pond_area_total_m2 = np.zeros((n_lat, n_lon), dtype=np.float64)
    pond_area_marine_m2 = np.zeros((n_lat, n_lon), dtype=np.float64)
    pond_area_fresh_m2 = np.zeros((n_lat, n_lon), dtype=np.float64)
    pond_area_marine_15km_m2 = np.zeros((n_lat, n_lon), dtype=np.float64)
    continent_area_m2 = np.zeros((len(CONTINENT_CODES), n_lat, n_lon), dtype=np.float64)

    raw_total_km2 = 0.0
    n_polygons_total = 0
    n_polygons_split = 0
    continent_summary_km2: dict[str, dict[str, float]] = {}
    country_summary_km2: dict[str, dict[str, float]] = {}

    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(lcap_zip, "r") as zf:
            zf.extractall(td)

        for cont_name, cont_id in CONTINENT_CODES.items():
            cont_dir = Path(td) / "GlobalAquaculturePonds" / cont_name
            shp_files = list(cont_dir.glob("*.shp"))
            if not shp_files:
                continue
            gdf = gpd.read_file(shp_files[0])
            gdf_ea = gdf.explode(index_parts=False).reset_index(drop=True)
            areas_ea = gdf_ea.geometry.area.to_numpy(dtype=np.float64)
            valid = areas_ea > 0.0
            gdf_ea = gdf_ea.loc[valid].reset_index(drop=True)
            areas_ea = areas_ea[valid]

            raw_total_km2 += float(areas_ea.sum() * 1e-6)
            n_polygons_total += len(gdf_ea)

            # Reproject to EPSG:4326 for 0.25-deg binning and EPSG:3857 for coastline distance
            gdf_4326 = gdf_ea.to_crs("EPSG:4326")
            bounds = gdf_4326.geometry.bounds.to_numpy(dtype=np.float64)  # minx, miny, maxx, maxy

            # Compute polygon centroids in EPSG:4326 & distance to 10m coastline
            cents_ea = gdf_ea.geometry.centroid
            cents_4326 = gpd.GeoSeries(cents_ea, crs=gdf_ea.crs).to_crs("EPSG:4326")
            cents_3857 = gpd.GeoSeries(cents_ea, crs=gdf_ea.crs).to_crs("EPSG:3857")
            cent_lats = cents_4326.y.to_numpy(dtype=np.float64)
            cent_lons = cents_4326.x.to_numpy(dtype=np.float64)

            # Vectorized nearest coastline lookup via shapely STRtree
            nearest_pairs = coast_sindex.nearest(cents_3857, return_all=False)
            coast_geoms = coast_3857.geometry.iloc[nearest_pairs[1]].to_numpy()
            c3857_arr = cents_3857.to_numpy()
            dist_m = np.array([g.distance(cg) for g, cg in zip(c3857_arr, coast_geoms)], dtype=np.float64)
            dist_km = (dist_m / 1000.0) * np.cos(np.deg2rad(np.clip(cent_lats, -85.0, 85.0)))

            p_marine = 1.0 / (1.0 + np.exp(-np.clip(b0 + b1 * np.log1p(dist_km), -30.0, 30.0)))
            is_marine_15 = (dist_km <= 15.0).astype(np.float64)

            # Determine grid cell indices for bounding boxes
            ix0 = np.clip(np.floor((bounds[:, 0] + 180.0) / 0.25).astype(int), 0, n_lon - 1)
            ix1 = np.clip(np.floor((bounds[:, 2] + 180.0) / 0.25).astype(int), 0, n_lon - 1)
            iy0 = np.clip(np.floor((bounds[:, 1] + 90.0) / 0.25).astype(int), 0, n_lat - 1)
            iy1 = np.clip(np.floor((bounds[:, 3] + 90.0) / 0.25).astype(int), 0, n_lat - 1)

            single_cell = (ix0 == ix1) & (iy0 == iy1)

            # Fast vectorized accumulation for single-cell polygons (>98% of polygons)
            sc_idx = np.where(single_cell)[0]
            if len(sc_idx) > 0:
                iy_sc = iy0[sc_idx]
                ix_sc = ix0[sc_idx]
                a_sc = areas_ea[sc_idx]
                pm_sc = p_marine[sc_idx]
                m15_sc = is_marine_15[sc_idx]
                np.add.at(pond_area_total_m2, (iy_sc, ix_sc), a_sc)
                np.add.at(pond_area_marine_m2, (iy_sc, ix_sc), a_sc * pm_sc)
                np.add.at(pond_area_fresh_m2, (iy_sc, ix_sc), a_sc * (1.0 - pm_sc))
                np.add.at(pond_area_marine_15km_m2, (iy_sc, ix_sc), a_sc * m15_sc)
                np.add.at(continent_area_m2[cont_id - 1], (iy_sc, ix_sc), a_sc)

            # Exact geometric split for multi-cell polygons crossing 0.25-deg boundaries
            mc_idx = np.where(~single_cell)[0]
            n_polygons_split += len(mc_idx)
            geoms_4326 = gdf_4326.geometry.to_numpy()
            for idx in mc_idx:
                geom = geoms_4326[idx]
                if not geom.is_valid:
                    geom = geom.buffer(0)
                total_a = areas_ea[idx]
                pm = p_marine[idx]
                m15 = is_marine_15[idx]
                cell_parts = []
                w_sum = 0.0
                for iy in range(iy0[idx], iy1[idx] + 1):
                    lat_min = -90.0 + iy * 0.25
                    lat_max = lat_min + 0.25
                    cos_w = np.cos(np.deg2rad(0.5 * (lat_min + lat_max)))
                    for ix in range(ix0[idx], ix1[idx] + 1):
                        lon_min = -180.0 + ix * 0.25
                        lon_max = lon_min + 0.25
                        inter = geom.intersection(box(lon_min, lat_min, lon_max, lat_max))
                        if not inter.is_empty:
                            w = inter.area * cos_w
                            if w > 0:
                                cell_parts.append((iy, ix, w))
                                w_sum += w
                if w_sum > 0:
                    for iy, ix, w in cell_parts:
                        frac = w / w_sum
                        part_a = total_a * frac
                        pond_area_total_m2[iy, ix] += part_a
                        pond_area_marine_m2[iy, ix] += part_a * pm
                        pond_area_fresh_m2[iy, ix] += part_a * (1.0 - pm)
                        pond_area_marine_15km_m2[iy, ix] += part_a * m15
                        continent_area_m2[cont_id - 1, iy, ix] += part_a
                else:
                    # Fallback to centroid cell if degenerate geometry
                    iy_c = int(np.clip(np.floor((cent_lats[idx] + 90.0) / 0.25), 0, n_lat - 1))
                    ix_c = int(np.clip(np.floor((cent_lons[idx] + 180.0) / 0.25), 0, n_lon - 1))
                    pond_area_total_m2[iy_c, ix_c] += total_a
                    pond_area_marine_m2[iy_c, ix_c] += total_a * pm
                    pond_area_fresh_m2[iy_c, ix_c] += total_a * (1.0 - pm)
                    pond_area_marine_15km_m2[iy_c, ix_c] += total_a * m15
                    continent_area_m2[cont_id - 1, iy_c, ix_c] += total_a

            # Summarize continent & top countries
            cont_tot = float(areas_ea.sum() * 1e-6)
            cont_mar = float((areas_ea * p_marine).sum() * 1e-6)
            cont_fr = cont_tot - cont_mar
            continent_summary_km2[cont_name] = {
                "total_km2": round(cont_tot, 2),
                "freshwater_km2": round(cont_fr, 2),
                "marine_brackish_km2": round(cont_mar, 2),
                "marine_share_pct": round(100.0 * cont_mar / max(cont_tot, 1e-9), 1),
            }
            if "NAME_0" in gdf_ea.columns:
                tmp_df = pd.DataFrame(
                    {
                        "country": gdf_ea["NAME_0"].astype(str),
                        "total": areas_ea * 1e-6,
                        "fresh": areas_ea * (1.0 - p_marine) * 1e-6,
                        "marine": areas_ea * p_marine * 1e-6,
                    }
                )
                for ctry, grp in tmp_df.groupby("country"):
                    prev = country_summary_km2.get(ctry, {"total_km2": 0.0, "freshwater_km2": 0.0, "marine_brackish_km2": 0.0})
                    prev["total_km2"] = round(prev["total_km2"] + float(grp["total"].sum()), 2)
                    prev["freshwater_km2"] = round(prev["freshwater_km2"] + float(grp["fresh"].sum()), 2)
                    prev["marine_brackish_km2"] = round(prev["marine_brackish_km2"] + float(grp["marine"].sum()), 2)
                    country_summary_km2[ctry] = prev

            print(
                f"  [LCAP] {cont_name:13s}: {len(gdf_ea):6d} polys ({len(mc_idx):4d} split), "
                f"area={cont_tot:8.1f} km2 (fresh={cont_fr:7.1f}, marine={cont_mar:7.1f})"
            )

    # Convert to grid fractions
    pond_frac_total = pond_area_total_m2 / area_m2
    pond_frac_fresh = pond_area_fresh_m2 / area_m2
    pond_frac_marine = pond_area_marine_m2 / area_m2
    pond_frac_marine_15km = pond_area_marine_15km_m2 / area_m2
    dominant_continent = np.where(
        pond_area_total_m2 > 0, np.argmax(continent_area_m2, axis=0) + 1, 0
    ).astype(np.int8)

    gridded_total_km2 = float((pond_frac_total * area_m2).sum() * 1e-6)
    gridded_fresh_km2 = float((pond_frac_fresh * area_m2).sum() * 1e-6)
    gridded_marine_km2 = float((pond_frac_marine * area_m2).sum() * 1e-6)
    area_closure_err_pct = abs(gridded_total_km2 - raw_total_km2) / raw_total_km2 * 100.0
    print(
        f"  [CLOSURE] Raw LCAP={raw_total_km2:.2f} km2 vs Gridded={gridded_total_km2:.2f} km2 "
        f"(err={area_closure_err_pct:.5f}%)"
    )

    # Load Bastviken & Johnson (2025) natural lake/reservoir masks, latitude zones, and season lengths
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(bastviken_zip, "r") as zf:
            zf.extractall(td)
        lakes_dir = Path(td) / "Inland_water_CH4_repository" / "Lakes"
        res_dir = Path(td) / "Inland_water_CH4_repository" / "Reservoirs"

        def load_bj_nc(path: Path, var_name: str) -> np.ndarray:
            ds = xr.open_dataset(path)
            arr = ds[var_name].values.astype(np.float64)
            lat0, lat1 = float(ds.lat.values[0]), float(ds.lat.values[-1])
            ds.close()
            if arr.shape == (1440, 720):
                arr = arr.T
            if lat0 > lat1:
                arr = arr[::-1, :]
            return np.where(np.isfinite(arr), arr, 0.0)

        bj_area_km2 = load_bj_nc(lakes_dir / "area_720x1440_JOY.nc", "area")
        lake_lt5000_frac = load_bj_nc(
            lakes_dir / "lake_HydroLakes_CCI_5000km_percent_025_1440X720_v1.nc",
            "gl_lakes_fr__lt5000_025ddf",
        ) / 100.0
        lake_10_100_frac = load_bj_nc(
            lakes_dir / "lake_HydroLAKES_CCI_10-100_percent_025_1440X720_v2.nc",
            "newlakes_10_100_pct",
        ) / 100.0
        lake_100_1k_frac = load_bj_nc(
            lakes_dir / "lake_HydroLAKES_CCI_100-1k_percent_025_1440X720_v2.nc",
            "newlakes_100_1k_pct",
        ) / 100.0
        lake_10k_100k_frac = load_bj_nc(
            lakes_dir / "lake_HydroLakes_CCI_10k-100k_percent_025_1440X720_v1.nc",
            "newlakes_10k_100k_pct",
        ) / 100.0
        lake_gt100k_frac = load_bj_nc(
            lakes_dir / "lake_HydroLakes_CCI_gt100k_percent_025_1440X720_v1.nc",
            "newlakes_gt100k_pct",
        ) / 100.0
        reservoir_frac = load_bj_nc(
            res_dir / "reservoir_HydroLakes_GRanD_GOOD_percent_025_1440X720_v2.nc",
            "Reservoir_Percent",
        ) / 100.0

        # Small natural waterbodies (<10 km2, capturing <0.1 km2 and 0.1-10 km2 lakes in HydroLAKES-CCI)
        nat_small_raw_frac = np.maximum(0.0, lake_lt5000_frac - lake_10_100_frac - lake_100_1k_frac)
        nat_small_deducted_frac, pond_frac_checked = deduct_natural_small_waterbody_overlap(
            nat_small_raw_frac, pond_frac_total
        )
        overlap_deducted_frac = nat_small_raw_frac - nat_small_deducted_frac
        overlap_deducted_km2 = float((overlap_deducted_frac * area_m2).sum() * 1e-6)
        nat_small_raw_km2 = float((nat_small_raw_frac * area_m2).sum() * 1e-6)
        nat_all_lakes_km2 = float(
            ((lake_lt5000_frac + 0.1 * (lake_10k_100k_frac + lake_gt100k_frac)) * area_m2).sum() * 1e-6
        )
        reservoir_km2 = float((reservoir_frac * area_m2).sum() * 1e-6)

        # Verify Bastviken & Johnson (2025) baseline lake CH4 emission from published gridded Excel
        # (D+E, Fall turnover, Ice out are in g CH4 m-2 yr-1 per grid cell area? Let's check units)
        # Load latitude zones (1=boreal/arctic, 2=temperate, 3=tropical/subtropical; already S->N)
        lz_raw = sio.loadmat(lakes_dir / "LAND_Latitude_Zones_MERRA2_Derived_v02.mat")[
            "LAND_ZONE_SEPERATE_025_degree"
        ]
        # Fill ocean/coastal cells using latitude fallback (|lat|<26 -> 3 tropical/subtropical,
        # 26<=|lat|<52 -> 2 temperate, >=52 -> 1 boreal/arctic)
        lat_2d = np.repeat(lats[:, np.newaxis], n_lon, axis=1)
        zone_fallback = np.where(np.abs(lat_2d) < 26.0, 3, np.where(np.abs(lat_2d) < 52.0, 2, 1))
        eco_zone_id = np.where(np.isfinite(lz_raw) & (lz_raw >= 1) & (lz_raw <= 3), lz_raw, zone_fallback).astype(
            np.int8
        )

        # Load ice-free season lengths (N->S in MAT file -> flip to S->N!)
        sl_mat = sio.loadmat(lakes_dir / "Season_Lengths_Future_v03_2080_2099.mat")

        def clean_season(key: str) -> np.ndarray:
            arr = sl_mat[key][::-1, :].astype(np.float32)  # flip N->S to S->N
            # Fill NaNs in coastal/low-latitude zones
            # First nearest neighbor fill within 4 cells for coastal ponds, then lat-based fallback
            arr = fill_coastal_nans(arr, max_dist_cells=4)
            lat_default = np.clip(365.0 - np.maximum(0.0, np.abs(lat_2d) - 32.0) * 6.5, 90.0, 365.0)
            arr = np.where(np.isfinite(arr), arr, lat_default)
            # In tropics/subtropics (|lat| < 30), aquaculture ponds are ice-free year-round
            arr = np.where(np.abs(lat_2d) < 30.0, 365.0, arr)
            return np.clip(arr, 60.0, 365.0).astype(np.float32)

        season_base = clean_season("Lake_Season")
        season_ssp1 = np.maximum(season_base, clean_season("Lake_Season_SSP1"))
        season_ssp2 = np.maximum(season_base, clean_season("Lake_Season_SSP2"))
        season_ssp3 = np.maximum(season_base, clean_season("Lake_Season_SSP3"))
        season_ssp5 = np.maximum(season_base, clean_season("Lake_Season_SSP5"))

    # Rescale fresh/marine proportionally if total was capped at 1.0 (rare/never)
    scale_check = np.where(pond_frac_total > 0, pond_frac_checked / np.where(pond_frac_total > 0, pond_frac_total, 1.0), 1.0)
    pond_frac_total = pond_frac_checked
    pond_frac_fresh = pond_frac_fresh * scale_check
    pond_frac_marine = pond_frac_marine * scale_check

    ds = xr.Dataset(
        data_vars={
            "pond_fraction_total": (("lat", "lon"), pond_frac_total.astype(np.float32)),
            "pond_fraction_freshwater": (("lat", "lon"), pond_frac_fresh.astype(np.float32)),
            "pond_fraction_marine_brackish": (("lat", "lon"), pond_frac_marine.astype(np.float32)),
            "pond_fraction_marine_15km": (("lat", "lon"), pond_frac_marine_15km.astype(np.float32)),
            "pond_area_km2": (("lat", "lon"), (pond_frac_total * area_m2 * 1e-6).astype(np.float32)),
            "grid_area_m2": (("lat", "lon"), area_m2.astype(np.float64)),
            "bastviken_area_km2": (("lat", "lon"), bj_area_km2.astype(np.float64)),
            "natural_small_lake_frac_raw": (("lat", "lon"), nat_small_raw_frac.astype(np.float32)),
            "natural_small_lake_frac_deducted": (("lat", "lon"), nat_small_deducted_frac.astype(np.float32)),
            "overlap_deducted_frac": (("lat", "lon"), overlap_deducted_frac.astype(np.float32)),
            "reservoir_frac": (("lat", "lon"), reservoir_frac.astype(np.float32)),
            "ecoclimatic_zone_id": (("lat", "lon"), eco_zone_id),
            "dominant_continent_id": (("lat", "lon"), dominant_continent),
            "ice_free_days_baseline": (("lat", "lon"), season_base),
            "ice_free_days_ssp126": (("lat", "lon"), season_ssp1),
            "ice_free_days_ssp245": (("lat", "lon"), season_ssp2),
            "ice_free_days_ssp370": (("lat", "lon"), season_ssp3),
            "ice_free_days_ssp585": (("lat", "lon"), season_ssp5),
        },
        coords={"lat": lats, "lon": lons},
        attrs={
            "title": "Global 0.25-deg LCAP Aquaculture Pond Fraction & Bastviken (2025) Waterbody Mask Alignment",
            "source_lcap": "Zenodo 10.5281/zenodo.5643036 (Wang et al. 2022)",
            "source_bastviken": "Zenodo 10.5281/zenodo.17193077 (Bastviken & Johnson 2025)",
            "ecoclimatic_zone_legend": "1=boreal_arctic, 2=temperate, 3=tropical_subtropical",
            "continent_legend": json.dumps(CONTINENT_CODES),
            "salinity_partition_method": "Logistic P(marine|log1p(dist_coast_km)) calibrated on audited sites",
        },
    )
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_nc, encoding=encoding)

    # Top 15 countries by area
    top_countries = dict(
        sorted(country_summary_km2.items(), key=lambda kv: -kv[1]["total_km2"])[:15]
    )

    # Breakdown by ecoclimatic zone
    zone_names = {1: "boreal_arctic", 2: "temperate", 3: "tropical_subtropical"}
    zone_area_km2 = {}
    for zid, zname in zone_names.items():
        mask = eco_zone_id == zid
        ztot = float((pond_frac_total[mask] * area_m2[mask]).sum() * 1e-6)
        zfr = float((pond_frac_fresh[mask] * area_m2[mask]).sum() * 1e-6)
        zmar = float((pond_frac_marine[mask] * area_m2[mask]).sum() * 1e-6)
        zone_area_km2[zname] = {
            "total_km2": round(ztot, 2),
            "freshwater_km2": round(zfr, 2),
            "marine_brackish_km2": round(zmar, 2),
            "share_of_global_pct": round(100.0 * ztot / gridded_total_km2, 2),
        }

    diag = {
        "raw_lcap_total_km2": round(raw_total_km2, 2),
        "gridded_lcap_total_km2": round(gridded_total_km2, 2),
        "gridded_freshwater_km2": round(gridded_fresh_km2, 2),
        "gridded_marine_brackish_km2": round(gridded_marine_km2, 2),
        "gridded_marine_15km_km2": round(float((pond_frac_marine_15km * area_m2).sum() * 1e-6), 2),
        "freshwater_share_pct": round(100.0 * gridded_fresh_km2 / gridded_total_km2, 2),
        "marine_brackish_share_pct": round(100.0 * gridded_marine_km2 / gridded_total_km2, 2),
        "area_closure_error_pct": round(area_closure_err_pct, 6),
        "n_lcap_polygons_total": int(n_polygons_total),
        "n_lcap_polygons_split_across_cells": int(n_polygons_split),
        "n_active_0p25deg_pond_cells": int((pond_frac_total > 0).sum()),
        "natural_small_lake_raw_km2": round(nat_small_raw_km2, 2),
        "natural_all_lakes_effective_km2": round(nat_all_lakes_km2, 2),
        "natural_reservoirs_km2": round(reservoir_km2, 2),
        "overlap_deducted_km2": round(overlap_deducted_km2, 2),
        "overlap_pct_of_lcap": round(100.0 * overlap_deducted_km2 / gridded_total_km2, 2),
        "overlap_pct_of_natural_small_lakes": round(100.0 * overlap_deducted_km2 / max(nat_small_raw_km2, 1.0), 4),
        "salinity_distance_model": sal_model,
        "by_ecoclimatic_zone_km2": zone_area_km2,
        "by_continent_km2": continent_summary_km2,
        "top15_countries_km2": top_countries,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_diag.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"[PHASE A DONE] Saved {out_nc} ({diag['n_active_0p25deg_pond_cells']} active pond cells; "
        f"overlap deducted={overlap_deducted_km2:.1f} km2 = {diag['overlap_pct_of_lcap']:.1f}% of LCAP; "
        f"{diag['elapsed_seconds']}s)"
    )
    return diag


def fetch_and_regrid_cruts_baseline(session: requests.Session) -> np.ndarray:
    """Download WorldClim 2.1 CRU-TS 4.06 10m monthly tmin/tmax (2000-2019), average to
    2000-2019 monthly mean tas, and conservatively regrid to 0.25 deg (12, 720, 1440)."""
    urls = [
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m/wc2.1_cruts4.06_10m_tmax_2000-2009.zip",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m/wc2.1_cruts4.06_10m_tmax_2010-2019.zip",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m/wc2.1_cruts4.06_10m_tmin_2000-2009.zip",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.06/10m/wc2.1_cruts4.06_10m_tmin_2010-2019.zip",
    ]
    print("[PHASE B.1] Downloading & regridding CRU-TS 4.06 (2000-2019) monthly tmin/tmax...")
    t0 = time.time()

    def process_zip(url: str) -> np.ndarray:
        r = session.get(url, timeout=180)
        r.raise_for_status()
        monthly_sum = np.zeros((12, 1080, 2160), dtype=np.float64)
        monthly_cnt = np.zeros((12, 1080, 2160), dtype=np.int16)
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            tifs = sorted([n for n in zf.namelist() if n.endswith(".tif")])
            for name in tifs:
                # Filename format: wc2.1_cruts4.06_10m_tmax_2000-01.tif
                month_idx = int(name.rsplit("-", 1)[1].split(".")[0]) - 1
                raw = zf.read(name)
                with rasterio.MemoryFile(raw) as mf:
                    with mf.open() as src:
                        arr = src.read(1).astype(np.float32)
                valid = np.isfinite(arr) & (arr > -120.0) & (arr < 80.0)
                monthly_sum[month_idx] += np.where(valid, arr, 0.0)
                monthly_cnt[month_idx] += valid.astype(np.int16)
        mean_10m = np.where(monthly_cnt > 0, monthly_sum / np.where(monthly_cnt > 0, monthly_cnt, 1), np.nan)
        return regrid_10m_to_0p25deg(mean_10m)

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(process_zip, urls))

    tmax_00_09, tmax_10_19, tmin_00_09, tmin_10_19 = results
    tmax_base = 0.5 * (tmax_00_09 + tmax_10_19)
    tmin_base = 0.5 * (tmin_00_09 + tmin_10_19)
    tas_base = 0.5 * (tmax_base + tmin_base)
    tas_base = fill_coastal_nans(tas_base, max_dist_cells=4).astype(np.float32)
    print(f"  [CRU-TS 2000-2019] Done in {time.time() - t0:.1f}s, global land mean={float(np.nanmean(tas_base)):.2f} C")
    return tas_base


def fetch_and_regrid_single_cmip6(
    session: requests.Session, gcm: str, ssp_code: str, period_str: str
) -> np.ndarray:
    """Download tmin and tmax for one (GCM, SSP, period) from WorldClim 2.1 CMIP6 10m
    and return conservatively regridded monthly tas (12, 720, 1440) in float32."""
    u_min = f"https://geodata.ucdavis.edu/cmip6/10m/{gcm}/{ssp_code}/wc2.1_10m_tmin_{gcm}_{ssp_code}_{period_str}.tif"
    u_max = f"https://geodata.ucdavis.edu/cmip6/10m/{gcm}/{ssp_code}/wc2.1_10m_tmax_{gcm}_{ssp_code}_{period_str}.tif"

    def read_tif(url: str) -> np.ndarray:
        r = session.get(url, timeout=180)
        r.raise_for_status()
        with rasterio.MemoryFile(r.content) as mf:
            with mf.open() as src:
                arr = src.read()  # (12, 1080, 2160)
        return arr

    tmin = read_tif(u_min)
    tmax = read_tif(u_max)
    tas_10m = 0.5 * (tmin + tmax)
    return regrid_10m_to_0p25deg(tas_10m)


def build_cmip6_temperature_grid(
    pond_nc: Path,
    master_csv: Path,
    out_nc: Path,
    out_backfill_csv: Path,
    out_diag: Path,
) -> dict:
    """Build 2000-2019 CRU-TS baseline + 20-model CMIP6 monthly tas NetCDF at 0.25 deg,
    plus pond-area-weighted 20-model individual warming trajectories and master temp backfill."""
    t_start = time.time()
    session = build_http_session()

    ds_pond = xr.open_dataset(pond_nc)
    lats = ds_pond["lat"].values
    lons = ds_pond["lon"].values
    pond_area_km2 = ds_pond["pond_area_km2"].values.astype(np.float64)
    eco_zone_id = ds_pond["ecoclimatic_zone_id"].values
    ds_pond.close()

    # 1. Baseline 2000-2019 monthly tas
    tas_base = fetch_and_regrid_cruts_baseline(session)  # (12, 720, 1440)

    # Weights for pond-area-weighted diagnostics (global + 3 climate zones)
    w_global = pond_area_km2 / np.sum(pond_area_km2)
    w_zones = {}
    for zid in [1, 2, 3]:
        wz = np.where(eco_zone_id == zid, pond_area_km2, 0.0)
        w_zones[zid] = wz / max(np.sum(wz), 1e-12)

    base_pond_monthly = np.array([np.nansum(tas_base[m] * w_global) for m in range(12)])

    # 2. 20-model CMIP6 across 4 SSPs x 4 future periods
    ssp_names = list(SSP_MAP.keys())
    period_names = list(PERIOD_MAP.keys())
    n_ssp = len(ssp_names)
    n_per = len(period_names)
    n_mod = len(CMIP6_20_MODELS)

    tas_ens_mean = np.zeros((n_ssp, n_per, 12, 720, 1440), dtype=np.float32)
    tas_ens_std = np.zeros((n_ssp, n_per, 12, 720, 1440), dtype=np.float32)
    # Exact per-model pond-weighted monthly warming delta (20 models x 4 SSPs x 4 periods x 12 months)
    gcm_pond_tas = np.zeros((n_mod, n_ssp, n_per, 12), dtype=np.float32)
    gcm_zone_dt = np.zeros((n_mod, n_ssp, n_per, 3), dtype=np.float32)

    # Process one (ssp, period) batch of 20 models at a time to keep memory bounded & progress transparent
    total_batches = n_ssp * n_per
    batch_i = 0
    print(f"[PHASE B.2] Fetching & regridding 20 CMIP6 models x {n_ssp} SSPs x {n_per} periods (640 GeoTIFFs)...")

    for s_idx, ssp_name in enumerate(ssp_names):
        ssp_code = SSP_MAP[ssp_name]
        for p_idx, per_name in enumerate(period_names):
            per_str = PERIOD_MAP[per_name]
            batch_i += 1
            tb = time.time()

            sum_arr = np.zeros((12, 720, 1440), dtype=np.float64)
            sum_sq = np.zeros((12, 720, 1440), dtype=np.float64)
            cnt_arr = np.zeros((12, 720, 1440), dtype=np.int16)

            def worker(m_idx: int, gcm: str) -> tuple[int, np.ndarray]:
                arr = fetch_and_regrid_single_cmip6(session, gcm, ssp_code, per_str)
                arr = fill_coastal_nans(arr, max_dist_cells=4)
                return m_idx, arr

            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(worker, m_i, gcm) for m_i, gcm in enumerate(CMIP6_20_MODELS)]
                for fut in as_completed(futs):
                    m_idx, arr = fut.result()
                    valid = np.isfinite(arr)
                    sum_arr += np.where(valid, arr, 0.0)
                    sum_sq += np.where(valid, arr.astype(np.float64) ** 2, 0.0)
                    cnt_arr += valid.astype(np.int16)

                    # Record per-model pond-weighted monthly tas & zone annual dT
                    for mo in range(12):
                        gcm_pond_tas[m_idx, s_idx, p_idx, mo] = float(np.nansum(arr[mo] * w_global))
                    dt_ann = np.nanmean(arr - tas_base, axis=0)
                    for zid in [1, 2, 3]:
                        gcm_zone_dt[m_idx, s_idx, p_idx, zid - 1] = float(np.nansum(dt_ann * w_zones[zid]))

            mean_arr = np.where(cnt_arr > 0, sum_arr / np.where(cnt_arr > 0, cnt_arr, 1), np.nan)
            var_arr = np.where(
                cnt_arr > 1,
                np.maximum(0.0, (sum_sq - (sum_arr**2) / np.where(cnt_arr > 0, cnt_arr, 1)) / np.maximum(cnt_arr - 1, 1)),
                0.0,
            )
            std_arr = np.sqrt(var_arr)

            tas_ens_mean[s_idx, p_idx] = mean_arr.astype(np.float32)
            tas_ens_std[s_idx, p_idx] = std_arr.astype(np.float32)

            pond_dt_mean = float(np.mean(gcm_pond_tas[:, s_idx, p_idx, :].mean(axis=1) - base_pond_monthly.mean()))
            pond_dt_std = float(np.std(gcm_pond_tas[:, s_idx, p_idx, :].mean(axis=1) - base_pond_monthly.mean(), ddof=1))
            print(
                f"  [{batch_i:2d}/{total_batches}] {ssp_name} {per_str}: "
                f"pond-weighted dT = +{pond_dt_mean:.2f} +/- {pond_dt_std:.2f} C ({time.time() - tb:.1f}s)"
            )

    # Save NetCDF
    ds_out = xr.Dataset(
        data_vars={
            "tas_baseline": (("month", "lat", "lon"), tas_base),
            "tas_cmip6_mean": (("scenario", "period", "month", "lat", "lon"), tas_ens_mean),
            "tas_cmip6_std": (("scenario", "period", "month", "lat", "lon"), tas_ens_std),
            "gcm_pond_weighted_tas": (("model", "scenario", "period", "month"), gcm_pond_tas),
            "gcm_zone_annual_dt": (("model", "scenario", "period", "zone"), gcm_zone_dt),
            "baseline_pond_weighted_tas": (("month",), base_pond_monthly.astype(np.float32)),
        },
        coords={
            "model": CMIP6_20_MODELS,
            "scenario": ssp_names,
            "period": period_names,
            "month": np.arange(1, 13, dtype=np.int8),
            "zone": ["boreal_arctic", "temperate", "tropical_subtropical"],
            "lat": lats,
            "lon": lons,
        },
        attrs={
            "title": "0.25-deg Monthly Surface Air Temperature: CRU-TS 4.06 (2000-2019) and 20-Model CMIP6 Ensemble",
            "baseline_source": "WorldClim 2.1 CRU-TS 4.06 10-arcmin monthly (tmin+tmax)/2 averaged 2000-2019",
            "cmip6_source": "WorldClim 2.1 downscaled CMIP6 20-GCM ensemble (tmin+tmax)/2 conservatively regridded to 0.25 deg",
            "units": "degC",
            "periods": json.dumps(PERIOD_MAP),
        },
    )
    encoding = {
        v: {"zlib": True, "complevel": 4}
        for v in ["tas_baseline", "tas_cmip6_mean", "tas_cmip6_std"]
    }
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    ds_out.to_netcdf(out_nc, encoding=encoding)

    # 3. Backfill sensitivity check for master_aquaculture_flux.csv (READ-ONLY!)
    df_master = pd.read_csv(master_csv)
    tas_ann_base = np.nanmean(tas_base, axis=0)  # (720, 1440)
    # Fill any tiny island cells within 8 cells for point extraction
    tas_ann_filled = fill_coastal_nans(tas_ann_base, max_dist_cells=8)

    iy_pts = np.clip(np.floor((df_master["latitude"].to_numpy() + 90.0) / 0.25).astype(int), 0, 719)
    ix_pts = np.clip(np.floor((df_master["longitude"].to_numpy() + 180.0) / 0.25).astype(int), 0, 1439)
    gridded_mat = tas_ann_filled[iy_pts, ix_pts]

    df_sens = df_master[
        ["record_id", "site_row_id", "country", "province", "latitude", "longitude", "gas_species", "water_temp_c", "temp_source"]
    ].copy()
    df_sens["gridded_cruts_2000_2019_mat_c"] = np.round(gridded_mat, 2)
    df_sens["diff_gridded_minus_master_c"] = np.round(df_sens["gridded_cruts_2000_2019_mat_c"] - df_sens["water_temp_c"], 2)
    df_sens["temp_backfilled_c"] = np.where(
        df_sens["temp_source"] == "regional_climatology_proxy_pending_ERA5",
        df_sens["gridded_cruts_2000_2019_mat_c"],
        df_sens["water_temp_c"],
    )
    df_sens.to_csv(out_backfill_csv, index=False)

    # Compare gridded vs reported MAT (validation) and pending proxy records
    rep = df_sens[df_sens["temp_source"] == "reported_site_MAT"]
    pend = df_sens[df_sens["temp_source"] == "regional_climatology_proxy_pending_ERA5"]
    rep_corr = float(np.corrcoef(rep["water_temp_c"], rep["gridded_cruts_2000_2019_mat_c"])[0, 1])
    rep_rmse = float(np.sqrt(np.mean((rep["gridded_cruts_2000_2019_mat_c"] - rep["water_temp_c"]) ** 2)))
    pend_rmse = float(np.sqrt(np.mean((pend["gridded_cruts_2000_2019_mat_c"] - pend["water_temp_c"]) ** 2)))
    pend_bias = float(np.mean(pend["gridded_cruts_2000_2019_mat_c"] - pend["water_temp_c"]))

    warming_summary = {}
    for s_idx, ssp_name in enumerate(ssp_names):
        warming_summary[ssp_name] = {}
        for p_idx, per_name in enumerate(period_names):
            dts = gcm_pond_tas[:, s_idx, p_idx, :].mean(axis=1) - base_pond_monthly.mean()
            warming_summary[ssp_name][per_name] = {
                "pond_weighted_dt_mean_c": round(float(np.mean(dts)), 3),
                "pond_weighted_dt_sd_c": round(float(np.std(dts, ddof=1)), 3),
                "pond_weighted_dt_p05_c": round(float(np.percentile(dts, 5)), 3),
                "pond_weighted_dt_p95_c": round(float(np.percentile(dts, 95)), 3),
            }

    diag = {
        "n_cmip6_models": n_mod,
        "cmip6_models": CMIP6_20_MODELS,
        "baseline_pond_weighted_mat_c": round(float(base_pond_monthly.mean()), 3),
        "warming_summary_pond_weighted_c": warming_summary,
        "master_temp_validation": {
            "reported_mat_n_records": int(len(rep)),
            "reported_mat_r": round(rep_corr, 4),
            "reported_mat_rmse_c": round(rep_rmse, 3),
            "pending_proxy_n_records": int(len(pend)),
            "pending_proxy_n_unique_sites": int(pend["site_row_id"].nunique()),
            "pending_proxy_rmse_c": round(pend_rmse, 3),
            "pending_proxy_mean_bias_c": round(pend_bias, 3),
        },
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    out_diag.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"[PHASE B DONE] Saved {out_nc} & {out_backfill_csv} in {diag['elapsed_seconds']}s "
        f"(reported MAT r={rep_corr:.3f}, RMSE={rep_rmse:.2f} C; pending proxy bias={pend_bias:+.2f} C)"
    )
    return diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess LCAP ponds and 20-model CMIP6 temperatures to 0.25 deg.")
    parser.add_argument("--skip-lcap", action="store_true", help="Skip Phase A if NetCDF already exists.")
    parser.add_argument("--skip-cmip6", action="store_true", help="Skip Phase B if NetCDF already exists.")
    args = parser.parse_args()

    lcap_nc = Path("data/processed/lcap_pond_fraction_0p25deg.nc")
    lcap_diag = Path("data/processed/lcap_rasterization_diagnostics.json")
    cmip6_nc = Path("data/processed/cmip6_20model_tas_0p25deg.nc")
    backfill_csv = Path("data/processed/master_temp_backfill_sensitivity.csv")
    cmip6_diag = Path("data/processed/cmip6_climate_diagnostics.json")
    master_csv = Path("data/processed/master_aquaculture_flux.csv")

    if not (args.skip_lcap and lcap_nc.exists()):
        build_lcap_pond_grid(
            lcap_zip=Path("data/raw/5643036_GlobalAquaculturePonds.zip"),
            bastviken_zip=Path("data/raw/17193077_DATASET01.zip"),
            master_csv=master_csv,
            out_nc=lcap_nc,
            out_diag=lcap_diag,
        )
    else:
        print(f"[SKIP] {lcap_nc} already exists.")

    if not (args.skip_cmip6 and cmip6_nc.exists()):
        build_cmip6_temperature_grid(
            pond_nc=lcap_nc,
            master_csv=master_csv,
            out_nc=cmip6_nc,
            out_backfill_csv=backfill_csv,
            out_diag=cmip6_diag,
        )
    else:
        print(f"[SKIP] {cmip6_nc} already exists.")


if __name__ == "__main__":
    main()
