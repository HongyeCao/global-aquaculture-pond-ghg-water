"""Phase V4.1 (Task B): Extract and align global 0.25 deg (720 x 1440) hydrological &
coastal land constraint layers from Google Earth Engine (GEE):

1. GRACE / GRACE-FO Mascon CRI (2002-2024, NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI):
   - Deseasonalized (annual + semi-annual harmonic removal) OLS linear trend `dTWS_dt` (cm H2O yr-1)
   - Exact Theil-Sen robust slope (cm H2O yr-1) and Mann-Kendall / Kendall-tau significance p-value
   - Groundwater over-exploitation depletion funnel mask (`dTWS_dt < -0.5 cm yr-1`)
   - Spherical-area-weighted conservative regridding from native 0.5 deg to 0.25 deg (720 x 1440)

2. WRI Aqueduct 4.0 Baseline Water Stress (WRI/Aqueduct_Water_Risk/V4/baseline_annual):
   - Rasterized `bws_raw` and `bws_score` [0-5] aligned identically to the 0.25 deg GHCIP grid

3. Coastal Zero-Mangrove Saline/Degraded Lowland IMTA Developable Cap (`A_imta_cap_km2`):
   - MERIT DEM (`MERIT/DEM/v1_0_3`) 0.025 deg sub-cell land elevation (< 20 m lowland fraction)
   - Exact spherical geodesic distance to coastline (< 60 km belt) via 3D unit-sphere cKDTree
   - Hard zero-mangrove exclusion mask (`ESA/WorldCover/v200` class 95 UNION `GMW_V3` 2020 = 0.0 km2)
   - Terrestrial/Coastal Protected Area deduction (`WCMC/WDPA/current/polygons`, `REALM != 'Marine'`)
   - Modified/degraded & salt-affected coastal land fractions (`ESA/WorldCover/v200` classes 40/60
     + Ivushkin et al. 2019 `projects/sat-io/open-datasets/global_soil_salinity` 2016 mosaic)

Output:
   `data/processed/v4_hydro_land_constraints_0p25deg.nc` (exact 720 x 1440 grid matching
   `data/processed/ghcip_global_pond_mask_0p25deg.nc`)
   + `data/processed/v4_hydro_land_constraints_diagnostics.json`
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
from pathlib import Path
import time
from typing import Any

import ee
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import kendalltau, t as student_t
import xarray as xr

from src.units_and_physics import EARTH_AUTHALIC_RADIUS_M, compute_grid_area_m2

GHCIP_NC = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
WORLDCLIM_NC = Path("data/processed/worldclim_meteo_0p25deg.nc")
CACHE_DIR = Path("data/raw/v4_gee_cache")
OUT_NC = Path("data/processed/v4_hydro_land_constraints_0p25deg.nc")
OUT_DIAG = Path("data/processed/v4_hydro_land_constraints_diagnostics.json")

SENTINEL_NODATA = -9999.0


def init_gee() -> None:
    ee.Initialize()


def compute_pixels_with_retry(req: dict[str, Any], max_retries: int = 4) -> np.ndarray:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return ee.data.computePixels(req)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GEE computePixels failed after {max_retries} attempts: {last_err}")


def make_grid_spec(lon_min: float, lat_max: float, width: int, height: int, res_deg: float) -> dict[str, Any]:
    return {
        "dimensions": {"width": int(width), "height": int(height)},
        "affineTransform": {
            "scaleX": float(res_deg),
            "shearX": 0.0,
            "translateX": float(lon_min),
            "shearY": 0.0,
            "scaleY": -float(res_deg),
            "translateY": float(lat_max),
        },
        "crsCode": "EPSG:4326",
    }


# ---------------------------------------------------------------------------
# 1. GRACE / GRACE-FO Mascon CRI (2002-2024) Deseasonalized OLS + Theil-Sen
# ---------------------------------------------------------------------------


def fetch_grace_0p5_stack() -> tuple[np.ndarray, np.ndarray]:
    """Fetch all NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI monthly lwe_thickness grids at native 0.5 deg.
    Returns:
        times_yr: (T,) decimal year array
        stack_sn: (T, 360, 720) float32 south-to-north (-89.75 .. +89.75), NaN where missing
    """
    cache_file = CACHE_DIR / "grace_v04_mascon_cri_0p5deg_stack.npz"
    if cache_file.exists():
        npz = np.load(cache_file)
        print(f"[CACHE] Loaded GRACE 0.5 deg stack: {npz['stack_sn'].shape}")
        return npz["times_yr"], npz["stack_sn"]

    print("[GEE] Fetching NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI (2002-2024) at native 0.5 deg...")
    t0 = time.time()
    col = ee.ImageCollection("NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI").select("lwe_thickness").sort("system:time_start")
    ts_ms = col.aggregate_array("system:time_start").getInfo()
    n_img = len(ts_ms)
    times_yr = np.array(
        [
            dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).year
            + (dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).timetuple().tm_yday - 0.5) / 365.25
            for ms in ts_ms
        ],
        dtype=np.float64,
    )

    img_list = col.toList(n_img)
    chunk_size = 20
    chunks = [(i, min(i + chunk_size, n_img)) for i in range(0, n_img, chunk_size)]
    grid_0p5 = make_grid_spec(-180.0, 90.0, 720, 360, 0.5)

    def _fetch_chunk(start_idx: int, end_idx: int) -> tuple[int, np.ndarray]:
        sub = ee.ImageCollection(img_list.slice(start_idx, end_idx))
        stacked = sub.toBands().unmask(SENTINEL_NODATA).toFloat()
        arr = compute_pixels_with_retry(
            {"expression": stacked, "fileFormat": "NUMPY_NDARRAY", "grid": grid_0p5}
        )
        names = arr.dtype.names
        out = np.stack([arr[n] for n in names], axis=0).astype(np.float32)
        return start_idx, out

    parts: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_chunk, s, e): (s, e) for s, e in chunks}
        for fut in as_completed(futs):
            s, block = fut.result()
            parts[s] = block

    stack_ns = np.concatenate([parts[s] for s, _ in chunks], axis=0)
    stack_ns[stack_ns <= SENTINEL_NODATA + 1.0] = np.nan
    # Flip north-to-south -> south-to-north to match GHCIP (-89.875 .. +89.875)
    stack_sn = stack_ns[:, ::-1, :].copy()
    np.savez_compressed(cache_file, times_yr=times_yr, stack_sn=stack_sn)
    print(f"[OK] GRACE stack fetched in {time.time() - t0:.1f}s: shape={stack_sn.shape}, span={times_yr[0]:.2f}-{times_yr[-1]:.2f}")
    return times_yr, stack_sn


def compute_grace_trends_0p25deg(
    times_yr: np.ndarray,
    stack_sn_0p5: np.ndarray,
    land_mask_0p25: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit deseasonalized OLS trend, exact Theil-Sen robust slope, and Mann-Kendall p-value
    on GRACE 0.5 deg cells, then regrid conservatively with spherical area weights to 0.25 deg.
    """
    cache_file = CACHE_DIR / "grace_trends_0p25deg.npz"
    if cache_file.exists():
        npz = np.load(cache_file)
        print(f"[CACHE] Loaded GRACE 0.25 deg deseasonalized OLS & Theil-Sen trends")
        return {k: npz[k] for k in npz.files}

    t0 = time.time()
    n_t, n_lat5, n_lon5 = stack_sn_0p5.shape
    t_c = times_yr - times_yr.mean()
    # Joint harmonic + linear design matrix: [1, t, cos(2pi*t), sin(2pi*t), cos(4pi*t), sin(4pi*t)]
    w1 = 2.0 * np.pi * times_yr
    w2 = 4.0 * np.pi * times_yr
    X = np.column_stack([np.ones(n_t), t_c, np.cos(w1), np.sin(w1), np.cos(w2), np.sin(w2)])
    XtX_inv = np.linalg.inv(X.T @ X)
    pinv_X = XtX_inv @ X.T  # (6, T)
    se_scale_slope = np.sqrt(XtX_inv[1, 1])
    dof = n_t - X.shape[1]

    # Precompute upper-triangular pairwise time differences for exact vectorized Theil-Sen
    idx_i, idx_j = np.triu_indices(n_t, k=1)
    dt_pairs = (times_yr[idx_j] - times_yr[idx_i]).astype(np.float32)  # (28203,)

    # Restrict expensive Theil-Sen / Kendall-tau strictly to 0.5 deg cells overlapping land
    # (saves >70% compute over open ocean while still computing OLS globally)
    land_0p5 = land_mask_0p25.reshape(n_lat5, 2, n_lon5, 2).any(axis=(1, 3))

    y_all = stack_sn_0p5.reshape(n_t, -1)  # (T, N_cells)
    n_cells = y_all.shape[1]
    valid_all = np.all(np.isfinite(y_all), axis=0)

    # Vectorized OLS across all globally valid cells at once!
    ols_slope = np.full(n_cells, np.nan, dtype=np.float32)
    ols_p = np.full(n_cells, np.nan, dtype=np.float32)
    theilsen_slope = np.full(n_cells, np.nan, dtype=np.float32)
    mk_p = np.full(n_cells, np.nan, dtype=np.float32)

    v_idx = np.where(valid_all)[0]
    Yv = y_all[:, v_idx].astype(np.float64)  # (T, Nv)
    beta = pinv_X @ Yv  # (6, Nv)
    Yhat = X @ beta
    resid = Yv - Yhat
    s2 = np.sum(resid ** 2, axis=0) / dof
    se_b1 = np.sqrt(s2) * se_scale_slope
    t_stat = np.where(se_b1 > 0, beta[1] / se_b1, 0.0)
    p_ols = 2.0 * student_t.sf(np.abs(t_stat), df=dof)

    ols_slope[v_idx] = beta[1].astype(np.float32)
    ols_p[v_idx] = p_ols.astype(np.float32)

    # Deseasonalized series = observed - seasonal harmonic components (retaining intercept + trend + residual)
    seasonal_hat = X[:, 2:] @ beta[2:, :]
    Y_deseas_all = (Yv - seasonal_hat).astype(np.float32)

    # Exact Theil-Sen median pairwise slope + Kendall-tau p-value on all valid land cells
    # (and fallback to OLS slope over ocean cells where groundwater depletion is irrelevant)
    land_flat = land_0p5.ravel()
    land_v_mask = land_flat[v_idx]
    land_v_positions = np.where(land_v_mask)[0]
    print(
        f"[GRACE] Computing exact deseasonalized Theil-Sen & Mann-Kendall p-value for "
        f"{len(land_v_positions):,} land 0.5 deg cells..."
    )

    # Chunked vectorized Theil-Sen median (512 cells at a time -> ~58 MB RAM per batch)
    batch_sz = 512
    ts_land = np.empty(len(land_v_positions), dtype=np.float32)
    mk_land = np.empty(len(land_v_positions), dtype=np.float32)
    for b0 in range(0, len(land_v_positions), batch_sz):
        b1 = min(b0 + batch_sz, len(land_v_positions))
        pos_slice = land_v_positions[b0:b1]
        Yb = Y_deseas_all[:, pos_slice]  # (T, B)
        # Pairwise slopes: (N_pairs, B)
        dy = Yb[idx_j, :] - Yb[idx_i, :]
        slopes = dy / dt_pairs[:, None]
        ts_land[b0:b1] = np.median(slopes, axis=0).astype(np.float32)
        for k in range(b1 - b0):
            _, pv = kendalltau(times_yr, Yb[:, k])
            mk_land[b0 + k] = np.float32(pv if np.isfinite(pv) else 1.0)

    # Fill ocean valid cells with OLS slope & OLS p, overwrite land cells with exact Theil-Sen & MK p
    theilsen_slope[v_idx] = ols_slope[v_idx]
    mk_p[v_idx] = ols_p[v_idx]
    theilsen_slope[v_idx[land_v_positions]] = ts_land
    mk_p[v_idx[land_v_positions]] = mk_land

    ols_0p5 = ols_slope.reshape(n_lat5, n_lon5)
    olsp_0p5 = ols_p.reshape(n_lat5, n_lon5)
    ts_0p5 = theilsen_slope.reshape(n_lat5, n_lon5)
    mkp_0p5 = mk_p.reshape(n_lat5, n_lon5)

    # Exact area-conserving 0.5 deg -> 0.25 deg sub-cell projection:
    # Every 0.5 deg cell splits into 2x2 0.25 deg cells; assigning parent Mascon rate to its 4
    # sub-cells is strictly area-conserving (spherical area integral over any 0.5 deg cell is identical).
    def _upsample_conservative(arr05: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(arr05, 2, axis=0), 2, axis=1).astype(np.float32)

    out = {
        "grace_dtws_ols_cm_yr": _upsample_conservative(ols_0p5),
        "grace_dtws_ols_p": _upsample_conservative(olsp_0p5),
        "grace_dtws_theilsen_cm_yr": _upsample_conservative(ts_0p5),
        "grace_dtws_mk_p": _upsample_conservative(mkp_0p5),
    }
    # Verify exact spherical area-weighted global mass conservation between 0.5 deg and 0.25 deg
    _, _, area_0p5 = compute_grid_area_m2(0.5)
    _, _, area_0p25 = compute_grid_area_m2(0.25)
    v5 = np.isfinite(ts_0p5)
    v25 = np.isfinite(out["grace_dtws_theilsen_cm_yr"])
    mean5 = float(np.sum(ts_0p5[v5] * area_0p5[v5]) / np.sum(area_0p5[v5]))
    mean25 = float(np.sum(out["grace_dtws_theilsen_cm_yr"][v25] * area_0p25[v25]) / np.sum(area_0p25[v25]))
    assert abs(mean5 - mean25) < 1e-4, f"Area-weighted GRACE mean drift: {mean5} vs {mean25}"

    out["grace_gw_depletion_mask"] = (
        np.isfinite(out["grace_dtws_theilsen_cm_yr"]) & (out["grace_dtws_theilsen_cm_yr"] < -0.5) & land_mask_0p25
    ).astype(np.int8)
    out["grace_gw_depletion_sig_mask"] = (
        (out["grace_gw_depletion_mask"] == 1) & (out["grace_dtws_mk_p"] < 0.05)
    ).astype(np.int8)

    np.savez_compressed(cache_file, **out)
    print(
        f"[OK] GRACE trends computed & conservatively regridded in {time.time() - t0:.1f}s "
        f"(depletion cells < -0.5 cm/yr: {int(out['grace_gw_depletion_mask'].sum()):,}; "
        f"p<0.05: {int(out['grace_gw_depletion_sig_mask'].sum()):,})"
    )
    return out


# ---------------------------------------------------------------------------
# 2. WRI Aqueduct 4.0 Baseline Water Stress (0.25 deg)
# ---------------------------------------------------------------------------


def fetch_aqueduct_bws_0p25deg(land_mask_0p25: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize WRI/Aqueduct_Water_Risk/V4/baseline_annual (`bws_raw`, `bws_score`)
    onto the exact 720 x 1440 (0.25 deg) grid via parallel 60x60 deg land-bearing tiles.
    """
    cache_file = CACHE_DIR / "aqueduct_v4_bws_0p25deg.npz"
    if cache_file.exists():
        npz = np.load(cache_file)
        print(f"[CACHE] Loaded Aqueduct V4 BWS 0.25 deg: valid_score={int(np.isfinite(npz['bws_score']).sum()):,}")
        return npz["bws_raw"], npz["bws_score"]

    print("[GEE] Rasterizing WRI Aqueduct 4.0 BWS (bws_raw, bws_score) across land tiles...")
    t0 = time.time()
    bws_raw_ns = np.full((720, 1440), np.nan, dtype=np.float32)
    bws_score_ns = np.full((720, 1440), np.nan, dtype=np.float32)
    land_ns = land_mask_0p25[::-1, :]

    # 30x60 deg tiles from lat +85 down to -60 (avoids GEE EPSG:4326 North Pole 90.0 singularity;
    # Earth's northernmost land is 83.66 N, and Antarctica < -60 has no Aqueduct basins)
    lat_bands = [(20, 120), (120, 240), (240, 360), (360, 480), (480, 600)]  # rows from 85N..60N, 60N..30N, ..., -30..-60
    tiles = []
    for r0, r1 in lat_bands:
        lat_top = 90.0 - r0 * 0.25
        lat_bot = 90.0 - r1 * 0.25
        nrows = r1 - r0
        for c0 in range(0, 1440, 240):  # 60 deg lon width
            lon_left = -180.0 + c0 * 0.25
            lon_right = lon_left + 60.0
            if not land_ns[r0:r1, c0 : c0 + 240].any():
                continue
            tiles.append((r0, r1, nrows, c0, lon_left, lat_bot, lon_right, lat_top))

    print(f"[GEE] Aqueduct V4 land-bearing tiles to fetch: {len(tiles)}")

    def _fetch_tile(tile: tuple[int, int, int, int, float, float, float, float]) -> tuple[int, int, int, np.ndarray, np.ndarray]:
        r0, r1, nrows, c0, x0, y0, x1, y1 = tile
        geom = ee.Geometry.Rectangle([x0, y0, x1, y1], proj="EPSG:4326", geodesic=False)
        # Filter strictly to valid non-sentinel polygons (bws_score >= 0) and use mean reducer so
        # antimeridian-wrapped -9999 "No Data" polygons (e.g. Chukotka/Russia) never shadow the Americas.
        fc_score = (
            ee.FeatureCollection("WRI/Aqueduct_Water_Risk/V4/baseline_annual")
            .filterBounds(geom)
            .filter(ee.Filter.gte("bws_score", 0))
        )
        fc_raw = fc_score.filter(ee.Filter.gte("bws_raw", 0))
        img = (
            fc_raw.reduceToImage(["bws_raw"], ee.Reducer.mean())
            .rename("bws_raw")
            .addBands(fc_score.reduceToImage(["bws_score"], ee.Reducer.mean()).rename("bws_score"))
            .unmask(SENTINEL_NODATA)
            .toFloat()
        )
        grid = make_grid_spec(x0, y1, 240, nrows, 0.25)
        arr = compute_pixels_with_retry({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        raw = arr["bws_raw"].astype(np.float32)
        scr = arr["bws_score"].astype(np.float32)
        raw[raw <= -9000.0] = np.nan
        scr[scr <= -9000.0] = np.nan
        raw[raw < 0.0] = np.nan
        scr[scr < 0.0] = np.nan
        return r0, r1, c0, raw, scr

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_tile, t) for t in tiles]
        for fut in as_completed(futs):
            r0, r1, c0, raw, scr = fut.result()
            bws_raw_ns[r0:r1, c0 : c0 + 240] = raw
            bws_score_ns[r0:r1, c0 : c0 + 240] = scr

    bws_raw_sn = bws_raw_ns[::-1, :].copy()
    bws_score_sn = bws_score_ns[::-1, :].copy()
    np.savez_compressed(cache_file, bws_raw=bws_raw_sn, bws_score=bws_score_sn)
    print(
        f"[OK] Aqueduct V4 BWS fetched in {time.time() - t0:.1f}s "
        f"(valid score cells: {int(np.isfinite(bws_score_sn).sum()):,})"
    )
    return bws_raw_sn, bws_score_sn


# ---------------------------------------------------------------------------
# 3. Coastal Elevation, Distance to Coast, WorldCover v200, GMW v3, Soil Salinity, WDPA
# ---------------------------------------------------------------------------


def fetch_subgrid_land_dem_wc_salinity() -> dict[str, np.ndarray]:
    """Fetch 0.025 deg (10x10 = 100 samples per 0.25 deg cell) subgrid aggregates across
    global land-bearing 30x30 deg tiles (-60 to +75 deg lat) for:
    - MERIT DEM land fraction, mean elevation, and sub-cell lowland (< 20 m) fraction
    - ESA WorldCover v200 fractional classes: mangrove (95), cropland (40), bare/sparse (60),
      grass/shrub (20+30), wetland/water (80+90), tree cover (10)
    - Global Mangrove Watch v3 (2020) mangrove fraction
    - Ivushkin et al. (2019) Global Soil Salinity 2016 salt-affected fraction (class >= 2)
    """
    cache_file = CACHE_DIR / "subgrid_dem_wc_gmw_salinity_0p25deg.npz"
    if cache_file.exists():
        npz = np.load(cache_file)
        print(f"[CACHE] Loaded subgrid DEM + WorldCover + GMW + Soil Salinity 0.25 deg")
        return {k: npz[k] for k in npz.files}

    print("[GEE] Fetching 0.025 deg subgrid MERIT DEM + WorldCover v200 + GMW v3 + Soil Salinity...")
    t0 = time.time()

    # Quick coarse MERIT land mask at 0.25 deg (1.8s) to skip pure open-ocean 30x30 deg tiles!
    merit_img = ee.Image("MERIT/DEM/v1_0_3").select("dem")
    coarse_land = compute_pixels_with_retry(
        {
            "expression": merit_img.mask().toByte().rename("land"),
            "fileFormat": "NUMPY_NDARRAY",
            "grid": make_grid_spec(-180.0, 90.0, 1440, 720, 0.25),
        }
    )["land"]

    out_keys = [
        "land_frac",
        "merit_elev_mean_m",
        "elev_lt20m_frac",
        "mangrove_frac_wc200",
        "mangrove_frac_gmw2020",
        "wc_cropland_frac",
        "wc_bare_sparse_frac",
        "wc_grass_shrub_frac",
        "wc_wetland_water_frac",
        "soil_saline_frac",
    ]
    out_ns = {k: np.zeros((720, 1440), dtype=np.float32) for k in out_keys}
    out_ns["merit_elev_mean_m"][:] = np.nan

    # Tiles between +85 and -60 (avoids GEE EPSG:4326 exact 90.0 N pole singularity; Earth's northernmost land is 83.66 N)
    lat_bands = [(20, 120), (120, 240), (240, 360), (360, 480), (480, 600)]
    tiles = []
    for r0, r1 in lat_bands:
        lat_top = 90.0 - r0 * 0.25
        nrows = r1 - r0
        for c0 in range(0, 1440, 120):
            lon_left = -180.0 + c0 * 0.25
            if not coarse_land[r0:r1, c0 : c0 + 120].any():
                continue
            tiles.append((r0, r1, nrows, c0, lon_left, lat_top))

    print(f"[GEE] Land-bearing subgrid tiles to fetch: {len(tiles)}")

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    gmw2020 = ee.Image("projects/sat-io/open-datasets/GMW/extent/GMW_V3/gmw_v3_2020").unmask(0).gt(0)
    gss2016 = (
        ee.ImageCollection("projects/sat-io/open-datasets/global_soil_salinity")
        .filter(ee.Filter.stringContains("id_no", "2016"))
        .mosaic()
        .unmask(0)
        .gte(2)
        .setDefaultProjection("EPSG:4326", None, 1000)
    )

    dem_valid = merit_img.mask().toByte()
    dem_low20 = merit_img.gte(-5.0).And(merit_img.lt(20.0)).And(dem_valid).unmask(0).toByte()
    flags_img = ee.Image.cat(
        [
            dem_valid.rename("land"),
            dem_low20.rename("low20"),
            wc.eq(95).unmask(0).toByte().rename("mg_wc"),
            gmw2020.toByte().rename("mg_gmw"),
            wc.eq(40).unmask(0).toByte().rename("crop"),
            wc.eq(60).unmask(0).toByte().rename("bare"),
            wc.eq(20).Or(wc.eq(30)).unmask(0).toByte().rename("grass"),
            wc.eq(80).Or(wc.eq(90)).unmask(0).toByte().rename("wet"),
            gss2016.toByte().rename("sal"),
        ]
    )
    dem_int16 = merit_img.round().clamp(-500, 9000).unmask(-9999).toInt16().rename("dem")
    combo = flags_img.addBands(dem_int16)

    def _fetch_subtile(tile: tuple[int, int, int, int, float, float]) -> tuple[int, int, int, dict[str, np.ndarray]]:
        r0, r1, nrows, c0, x0, y1 = tile
        grid = make_grid_spec(x0, y1, 1200, nrows * 10, 0.025)
        arr = compute_pixels_with_retry({"expression": combo, "fileFormat": "NUMPY_NDARRAY", "grid": grid})

        def _blk_mean(band: str) -> np.ndarray:
            return arr[band].reshape(nrows, 10, 120, 10).mean(axis=(1, 3)).astype(np.float32)

        dem = arr["dem"].astype(np.float32).reshape(nrows, 10, 120, 10)
        dem_mask = dem > -9000.0
        dem_cnt = dem_mask.sum(axis=(1, 3))
        dem_sum = np.where(dem_mask, dem, 0.0).sum(axis=(1, 3))
        dem_mean = np.where(dem_cnt > 0, dem_sum / np.maximum(dem_cnt, 1), np.nan).astype(np.float32)

        res = {
            "land_frac": _blk_mean("land"),
            "merit_elev_mean_m": dem_mean,
            "elev_lt20m_frac": _blk_mean("low20"),
            "mangrove_frac_wc200": _blk_mean("mg_wc"),
            "mangrove_frac_gmw2020": _blk_mean("mg_gmw"),
            "wc_cropland_frac": _blk_mean("crop"),
            "wc_bare_sparse_frac": _blk_mean("bare"),
            "wc_grass_shrub_frac": _blk_mean("grass"),
            "wc_wetland_water_frac": _blk_mean("wet"),
            "soil_saline_frac": _blk_mean("sal"),
        }
        return r0, r1, c0, res

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_subtile, t) for t in tiles]
        for fut in as_completed(futs):
            r0, r1, c0, res = fut.result()
            for k, block in res.items():
                out_ns[k][r0:r1, c0 : c0 + 120] = block

    out_sn = {k: v[::-1, :].copy() for k, v in out_ns.items()}
    np.savez_compressed(cache_file, **out_sn)
    print(
        f"[OK] Subgrid DEM + WorldCover + GMW + Soil Salinity fetched in {time.time() - t0:.1f}s "
        f"(WC mangrove cells: {int((out_sn['mangrove_frac_wc200'] > 0).sum()):,}, "
        f"GMW mangrove cells: {int((out_sn['mangrove_frac_gmw2020'] > 0).sum()):,})"
    )
    return out_sn


def compute_exact_distance_to_coast_km(lats: np.ndarray, lons: np.ndarray, land_frac: np.ndarray) -> np.ndarray:
    """Compute exact spherical great-circle distance (km) from every 0.25 deg cell to the
    nearest ocean/coastline cell using 3D unit-sphere cKDTree.
    Cells that straddle the coastline (0 < land_frac < 0.99) have distance 0.0 km.
    """
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    ocean_mask = land_frac < 0.5
    coastal_edge = (land_frac > 0.0) & (land_frac < 0.99)

    def _to_xyz(lat_arr: np.ndarray, lon_arr: np.ndarray) -> np.ndarray:
        phi = np.deg2rad(lat_arr)
        lam = np.deg2rad(lon_arr)
        cphi = np.cos(phi)
        return np.column_stack([cphi * np.cos(lam), cphi * np.sin(lam), np.sin(phi)])

    ocean_xyz = _to_xyz(lat2d[ocean_mask], lon2d[ocean_mask])
    tree = cKDTree(ocean_xyz)

    all_xyz = _to_xyz(lat2d.ravel(), lon2d.ravel())
    chord_dist, _ = tree.query(all_xyz, k=1, workers=-1)
    # Exact spherical arc length from chord length c: theta = 2 * arcsin(c / 2)
    arc_rad = 2.0 * np.arcsin(np.clip(chord_dist * 0.5, 0.0, 1.0))
    dist_km = (arc_rad * (EARTH_AUTHALIC_RADIUS_M / 1000.0)).reshape(lat2d.shape).astype(np.float32)
    dist_km[ocean_mask | coastal_edge] = 0.0
    return dist_km


def fetch_wdpa_coastal_protected_frac(coastal_belt_mask_sn: np.ndarray) -> np.ndarray:
    """Fetch terrestrial + coastal WDPA protected area fraction (`WCMC/WDPA/current/polygons`,
    filtered to `REALM != 'Marine'` and `GIS_AREA >= 0.5` km2) at 0.125 deg subgrid (2x2 per
    0.25 deg cell) across all tiles intersecting the coastal lowland belt (< 60 km from coast
    & elev < 20 m). Uses a 45 s GEE deadline + adaptive quadtree subdivision + per-tile disk
    caching so ultra-dense European/North American Natura-2000 coastal belts never time out.
    """
    cache_file = CACHE_DIR / "wdpa_coastal_protected_frac_0p25deg.npz"
    if cache_file.exists():
        arr = np.load(cache_file)["wdpa_protected_frac"]
        print(f"[CACHE] Loaded WDPA coastal protected fraction: protected_cells={int((arr > 0).sum()):,}")
        return arr

    print("[GEE] Rasterizing WCMC/WDPA/current/polygons (REALM != 'Marine', GIS_AREA >= 0.5 km2) across coastal tiles...")
    t0 = time.time()
    ee.data.setDeadline(45_000)  # 45 s hard server-side deadline to prevent proxy hangs
    tile_cache_dir = CACHE_DIR / "wdpa_tiles"
    tile_cache_dir.mkdir(parents=True, exist_ok=True)

    belt_ns = coastal_belt_mask_sn[::-1, :]
    wdpa_ns = np.zeros((720, 1440), dtype=np.float32)

    # Initial tile queue: 15x15 deg globally (60x60 0.25 deg cells), pre-split into 5x5 deg (20x20 cells)
    # in ultra-dense WDPA regions (Europe [-15..45E, 30..75N] and North America [-135..-60E, 30..60N])
    # so every tile completes in ~2-10 s.
    initial_tiles: list[tuple[int, int, int, int]] = []  # (r0, c0, nr, nc) in 0.25 deg grid indices
    for r0 in range(60, 600, 60):  # +75N down to -60S
        lat_top = 90.0 - r0 * 0.25
        for c0 in range(0, 1440, 60):
            lon_left = -180.0 + c0 * 0.25
            if not belt_ns[r0 : r0 + 60, c0 : c0 + 60].any():
                continue
            in_dense_eu = (-15.0 <= lon_left < 45.0) and (30.0 < lat_top <= 75.0)
            in_dense_na = (-135.0 <= lon_left < -60.0) and (30.0 < lat_top <= 60.0)
            if in_dense_eu or in_dense_na:
                for dr in range(0, 60, 20):
                    for dc in range(0, 60, 20):
                        if belt_ns[r0 + dr : r0 + dr + 20, c0 + dc : c0 + dc + 20].any():
                            initial_tiles.append((r0 + dr, c0 + dc, 20, 20))
            else:
                initial_tiles.append((r0, c0, 60, 60))

    print(f"[GEE] Coastal-belt WDPA tiles to fetch (with Europe/NA pre-split): {len(initial_tiles)}")

    wdpa_fc = (
        ee.FeatureCollection("WCMC/WDPA/current/polygons")
        .filter(ee.Filter.neq("REALM", "Marine"))
        .filter(ee.Filter.gte("GIS_AREA", 0.5))
    )

    def _fetch_adaptive(r0: int, c0: int, nr: int, nc: int) -> np.ndarray:
        tfile = tile_cache_dir / f"wdpa_r{r0}_c{c0}_{nr}x{nc}.npy"
        if tfile.exists():
            return np.load(tfile)

        x0 = -180.0 + c0 * 0.25
        x1 = x0 + nc * 0.25
        y1 = 90.0 - r0 * 0.25
        y0 = y1 - nr * 0.25
        geom = ee.Geometry.Rectangle([x0, y0, x1, y1], proj="EPSG:4326", geodesic=False)
        sub = wdpa_fc.filterBounds(geom)
        img = ee.Image().byte().paint(sub, 1).unmask(0).rename("wdpa")
        grid = make_grid_spec(x0, y1, nc * 2, nr * 2, 0.125)
        try:
            arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})["wdpa"]
            blk = arr.reshape(nr, 2, nc, 2).mean(axis=(1, 3)).astype(np.float32)
            np.save(tfile, blk)
            return blk
        except Exception:
            # First fallback: conservative bounding-envelope paint at 0.25 deg (handles mega-vertex
            # polygons such as Yukon Delta NWR in ~20 s with zero under-protection).
            try:
                sub_env = sub.map(lambda f: ee.Feature(f.bounds()))
                img_env = ee.Image().byte().paint(sub_env, 1).unmask(0).rename("wdpa")
                grid_c = make_grid_spec(x0, y1, nc, nr, 0.25)
                arr = ee.data.computePixels(
                    {"expression": img_env, "fileFormat": "NUMPY_NDARRAY", "grid": grid_c}
                )["wdpa"]
                blk = arr.astype(np.float32)
                np.save(tfile, blk)
                return blk
            except Exception:
                # Secondary fallback: recursive 2x2 quadtree subdivision
                if nr >= 4 and nc >= 4 and (nr % 2 == 0) and (nc % 2 == 0):
                    hr, hc = nr // 2, nc // 2
                    out = np.zeros((nr, nc), dtype=np.float32)
                    for sr, sc in [(0, 0), (0, hc), (hr, 0), (hr, hc)]:
                        if belt_ns[r0 + sr : r0 + sr + hr, c0 + sc : c0 + sc + hc].any():
                            out[sr : sr + hr, sc : sc + hc] = _fetch_adaptive(r0 + sr, c0 + sc, hr, hc)
                    np.save(tfile, out)
                    return out
                raise

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_adaptive, r0, c0, nr, nc): (r0, c0, nr, nc) for r0, c0, nr, nc in initial_tiles}
        for fut in as_completed(futs):
            r0, c0, nr, nc = futs[fut]
            wdpa_ns[r0 : r0 + nr, c0 : c0 + nc] = fut.result()
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(initial_tiles):
                print(f"  [WDPA] {done_cnt}/{len(initial_tiles)} tiles completed ({time.time() - t0:.1f}s)")

    ee.data.setDeadline(0)  # restore default deadline
    wdpa_sn = wdpa_ns[::-1, :].copy()
    np.savez_compressed(cache_file, wdpa_protected_frac=wdpa_sn)
    print(f"[OK] WDPA coastal protected fraction fetched in {time.time() - t0:.1f}s (cells > 0: {int((wdpa_sn > 0).sum()):,})")
    return wdpa_sn


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NC.parent.mkdir(parents=True, exist_ok=True)

    # Load authoritative GHCIP V2 0.25 deg reference grid
    ds_ghcip = xr.open_dataset(GHCIP_NC)
    lats = ds_ghcip["lat"].values.astype(np.float64)
    lons = ds_ghcip["lon"].values.astype(np.float64)
    pond_frac_total = ds_ghcip["pond_fraction_total"].values.astype(np.float32)
    pond_area_km2 = ds_ghcip["pond_area_km2"].values.astype(np.float32)
    ds_ghcip.close()

    assert lats.shape == (720,) and lons.shape == (1440,), "Reference GHCIP grid must be (720, 1440)"
    lats_ref, lons_ref, cell_area_m2 = compute_grid_area_m2(0.25)
    assert np.allclose(lats, lats_ref) and np.allclose(lons, lons_ref), "Coordinate mismatch vs compute_grid_area_m2"
    cell_area_km2 = (cell_area_m2 / 1e6).astype(np.float32)

    # Also read WorldClim 0.25 deg elevation for cross-check
    ds_wc = xr.open_dataset(WORLDCLIM_NC)
    wc_elev_m = ds_wc["elev_m"].values.astype(np.float32)
    ds_wc.close()

    init_gee()

    # Step 1: Subgrid MERIT DEM + WorldCover v200 + GMW v3 + Global Soil Salinity
    sub = fetch_subgrid_land_dem_wc_salinity()
    land_mask_0p25 = sub["land_frac"] > 0.0

    # Step 2: Exact geodesic distance to coast (< 60 km belt)
    dist_to_coast_km = compute_exact_distance_to_coast_km(lats, lons, sub["land_frac"])

    # Coastal lowland belt: elev < 20 m (sub-cell lowland fraction > 0), dist < 60 km, non-polar (-60..+65 lat)
    lat2d = np.repeat(lats[:, None], 1440, axis=1)
    coastal_belt_mask = (
        (sub["elev_lt20m_frac"] > 0.0)
        & (dist_to_coast_km < 60.0)
        & (lat2d >= -60.0)
        & (lat2d <= 65.0)
    )

    # Step 3: GRACE 2002-2024 deseasonalized OLS + Theil-Sen trends
    times_yr, grace_stack_0p5 = fetch_grace_0p5_stack()
    grace_fields = compute_grace_trends_0p25deg(times_yr, grace_stack_0p5, land_mask_0p25)

    # Step 4: WRI Aqueduct 4.0 Baseline Water Stress (BWS)
    bws_raw, bws_score = fetch_aqueduct_bws_0p25deg(land_mask_0p25)
    high_bws_mask = (np.isfinite(bws_score) & (bws_score >= 3.0)).astype(np.int8)

    # Step 5: WDPA terrestrial + coastal protected areas over the coastal lowland belt
    wdpa_frac = fetch_wdpa_coastal_protected_frac(coastal_belt_mask)

    # Step 6: Compute Coastal Zero-Mangrove Saline/Degraded Lowland IMTA Cap (A_imta_cap_km2)
    # Hard Zero-Mangrove Gatekeeper: ANY pixel containing ESA WorldCover v200 class 95 OR GMW v3 2020
    # mangrove extent is STRICTLY locked to 0.0 km2 developable IMTA area (0 ha mangrove encroachment).
    mangrove_exclusion_mask = (
        (sub["mangrove_frac_wc200"] > 0.0) | (sub["mangrove_frac_gmw2020"] > 0.0)
    ).astype(np.int8)

    unprotected_factor = np.clip(1.0 - wdpa_frac, 0.0, 1.0)
    # Eligible non-mangrove, non-wetland, non-forest degraded/saline + conservative coastal lowland pool:
    # (a) Strictly saline or bare/degraded coastal lowland fraction (zero cropland conversion):
    saline_bare_frac = np.clip(sub["wc_bare_sparse_frac"] + sub["soil_saline_frac"], 0.0, 1.0)
    # Exclude permanent water / natural herbaceous wetlands from conversion
    non_wetland_lowland = np.clip(sub["elev_lt20m_frac"] - sub["wc_wetland_water_frac"], 0.0, 1.0)
    free_lowland_cap = np.clip(non_wetland_lowland - pond_frac_total, 0.0, 1.0)

    # Strictly saline/bare degraded cap (max 25% of cell area physical zoning cap)
    elig_saline_only = np.minimum(saline_bare_frac, free_lowland_cap) * unprotected_factor
    elig_saline_only = np.minimum(elig_saline_only, 0.25 * sub["land_frac"])

    # Full policy non-mangrove coastal IMTA cap: saline/bare degraded lowland + up to 15% of
    # already-modified low-lying coastal cropland (e.g., salinized deltaic paddies/barren margins),
    # strictly capped by available non-wetland lowland, unprotected fraction, and 25% zoning cap.
    elig_policy_frac = (
        np.minimum(saline_bare_frac + 0.15 * sub["wc_cropland_frac"], free_lowland_cap)
        * unprotected_factor
    )
    elig_policy_frac = np.minimum(elig_policy_frac, 0.25 * sub["land_frac"])

    # Apply hard coastal belt mask AND hard zero-mangrove exclusion (strictly 0.0 km2 on all mangrove cells)
    hard_allow = coastal_belt_mask & (mangrove_exclusion_mask == 0)
    A_imta_cap_km2 = np.where(hard_allow, elig_policy_frac * cell_area_km2, 0.0).astype(np.float32)
    A_imta_saline_only_km2 = np.where(hard_allow, elig_saline_only * cell_area_km2, 0.0).astype(np.float32)

    # Absolute numerical guarantee: zero mangrove encroachment
    A_imta_cap_km2[mangrove_exclusion_mask == 1] = 0.0
    A_imta_saline_only_km2[mangrove_exclusion_mask == 1] = 0.0
    assert float(A_imta_cap_km2[sub["mangrove_frac_wc200"] > 0.0].sum()) == 0.0
    assert float(A_imta_cap_km2[sub["mangrove_frac_gmw2020"] > 0.0].sum()) == 0.0

    # Assemble CF-compliant NetCDF4 dataset
    ds_out = xr.Dataset(
        data_vars={
            "cell_area_km2": (("lat", "lon"), cell_area_km2, {"units": "km2", "long_name": "Spherical grid cell area (WGS84 authalic)"}),
            "land_frac": (("lat", "lon"), sub["land_frac"], {"units": "1", "long_name": "MERIT DEM subgrid land fraction"}),
            "merit_elev_mean_m": (("lat", "lon"), sub["merit_elev_mean_m"], {"units": "m", "long_name": "MERIT DEM mean land elevation"}),
            "worldclim_elev_m": (("lat", "lon"), wc_elev_m, {"units": "m", "long_name": "WorldClim 2.1 mean elevation (reference)"}),
            "coastal_lowland_elev_lt20m_frac": (("lat", "lon"), sub["elev_lt20m_frac"], {"units": "1", "long_name": "Fraction of cell with MERIT DEM elevation < 20 m"}),
            "dist_to_coast_km": (("lat", "lon"), dist_to_coast_km, {"units": "km", "long_name": "Exact spherical geodesic distance to coastline"}),
            "coastal_belt_mask": (("lat", "lon"), coastal_belt_mask.astype(np.int8), {"units": "1", "long_name": "Coastal lowland belt mask (elev<20m & dist<60km & -60<=lat<=65)"}),
            "grace_dtws_ols_cm_yr": (("lat", "lon"), grace_fields["grace_dtws_ols_cm_yr"], {"units": "cm H2O yr-1", "long_name": "GRACE/GRACE-FO deseasonalized OLS TWS trend (2002-2024)"}),
            "grace_dtws_ols_p": (("lat", "lon"), grace_fields["grace_dtws_ols_p"], {"units": "1", "long_name": "Two-sided p-value of GRACE OLS trend"}),
            "grace_dtws_theilsen_cm_yr": (("lat", "lon"), grace_fields["grace_dtws_theilsen_cm_yr"], {"units": "cm H2O yr-1", "long_name": "GRACE/GRACE-FO deseasonalized Theil-Sen robust TWS trend (2002-2024)"}),
            "grace_dtws_mk_p": (("lat", "lon"), grace_fields["grace_dtws_mk_p"], {"units": "1", "long_name": "Mann-Kendall / Kendall-tau p-value of deseasonalized GRACE trend"}),
            "grace_gw_depletion_mask": (("lat", "lon"), grace_fields["grace_gw_depletion_mask"], {"units": "1", "long_name": "Groundwater depletion hotspot mask (Theil-Sen dTWS/dt < -0.5 cm yr-1)"}),
            "grace_gw_depletion_sig_mask": (("lat", "lon"), grace_fields["grace_gw_depletion_sig_mask"], {"units": "1", "long_name": "Statistically significant groundwater depletion mask (dTWS/dt < -0.5 & p < 0.05)"}),
            "aqueduct_bws_raw": (("lat", "lon"), bws_raw, {"units": "1", "long_name": "WRI Aqueduct 4.0 Baseline Water Stress raw withdrawal/supply ratio"}),
            "aqueduct_bws_score": (("lat", "lon"), bws_score, {"units": "0-5", "long_name": "WRI Aqueduct 4.0 Baseline Water Stress score [0=low, 5=extremely high]"}),
            "aqueduct_high_water_stress_mask": (("lat", "lon"), high_bws_mask, {"units": "1", "long_name": "High-to-extremely-high Baseline Water Stress mask (bws_score >= 3.0)"}),
            "mangrove_frac_wc200": (("lat", "lon"), sub["mangrove_frac_wc200"], {"units": "1", "long_name": "ESA WorldCover v200 mangrove (class 95) subgrid fraction"}),
            "mangrove_frac_gmw2020": (("lat", "lon"), sub["mangrove_frac_gmw2020"], {"units": "1", "long_name": "Global Mangrove Watch v3 (2020) mangrove subgrid fraction"}),
            "mangrove_exclusion_mask": (("lat", "lon"), mangrove_exclusion_mask, {"units": "1", "long_name": "Hard zero-mangrove exclusion mask (WC200 class 95 OR GMW 2020 > 0)"}),
            "wdpa_protected_frac": (("lat", "lon"), wdpa_frac, {"units": "1", "long_name": "WCMC WDPA terrestrial/coastal protected area fraction"}),
            "wc_cropland_frac": (("lat", "lon"), sub["wc_cropland_frac"], {"units": "1", "long_name": "ESA WorldCover v200 cropland (class 40) fraction"}),
            "wc_bare_sparse_frac": (("lat", "lon"), sub["wc_bare_sparse_frac"], {"units": "1", "long_name": "ESA WorldCover v200 bare/sparse vegetation (class 60) fraction"}),
            "wc_wetland_water_frac": (("lat", "lon"), sub["wc_wetland_water_frac"], {"units": "1", "long_name": "ESA WorldCover v200 permanent water + herbaceous wetland (80+90) fraction"}),
            "soil_saline_frac": (("lat", "lon"), sub["soil_saline_frac"], {"units": "1", "long_name": "Ivushkin et al. (2019) Global Soil Salinity 2016 salt-affected fraction (class>=2)"}),
            "A_imta_cap_km2": (("lat", "lon"), A_imta_cap_km2, {"units": "km2", "long_name": "Zero-mangrove coastal saline/degraded lowland IMTA developable physical area cap"}),
            "A_imta_saline_only_km2": (("lat", "lon"), A_imta_saline_only_km2, {"units": "km2", "long_name": "Strict saline/bare-only zero-mangrove coastal IMTA area cap (zero cropland conversion)"}),
        },
        coords={"lat": lats, "lon": lons},
        attrs={
            "title": "Global 0.25 deg Hydrological Stress, GRACE Groundwater Trend, and Zero-Mangrove Coastal Land Constraints (Phase V4.1)",
            "grid_alignment_reference": str(GHCIP_NC),
            "grace_source": "NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI (JPL RL06.1M CRI Mascon, 2002-04 to 2024-09, n=238)",
            "aqueduct_source": "WRI/Aqueduct_Water_Risk/V4/baseline_annual",
            "landcover_source": "ESA/WorldCover/v200 (10 m aggregated via 0.025 deg subgrid) + GMW v3 (2020)",
            "protected_areas_source": "WCMC/WDPA/current/polygons (REALM != Marine)",
            "soil_salinity_source": "projects/sat-io/open-datasets/global_soil_salinity (Ivushkin et al. 2019, 2016 mosaic)",
            "dem_source": "MERIT/DEM/v1_0_3 (0.025 deg subgrid)",
            "mangrove_encroachment_policy": "STRICT_ZERO_HA (A_imta_cap_km2 == 0.0 for every pixel with WC200 class 95 or GMW 2020 > 0)",
        },
    )
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds_out.data_vars}
    ds_out.to_netcdf(OUT_NC, encoding=encoding)

    # Regional physical verification diagnostics
    def _reg_mean(arr: np.ndarray, lat0: float, lat1: float, lon0: float, lon1: float) -> float:
        m = (
            (lats[:, None] >= lat0)
            & (lats[:, None] <= lat1)
            & (lons[None, :] >= lon0)
            & (lons[None, :] <= lon1)
            & np.isfinite(arr)
            & land_mask_0p25
        )
        return float(np.sum(arr[m] * cell_area_km2[m]) / np.sum(cell_area_km2[m]))

    ncp_ts = _reg_mean(grace_fields["grace_dtws_theilsen_cm_yr"], 34.5, 40.0, 114.0, 119.0)
    ncp_ols = _reg_mean(grace_fields["grace_dtws_ols_cm_yr"], 34.5, 40.0, 114.0, 119.0)
    igp_ts = _reg_mean(grace_fields["grace_dtws_theilsen_cm_yr"], 25.0, 31.0, 74.0, 86.0)
    igp_ols = _reg_mean(grace_fields["grace_dtws_ols_cm_yr"], 25.0, 31.0, 74.0, 86.0)
    pond_cells = pond_area_km2 > 0.0
    pond_in_gw_depl_km2 = float(pond_area_km2[pond_cells & (grace_fields["grace_gw_depletion_mask"] == 1)].sum())
    pond_in_high_bws_km2 = float(pond_area_km2[pond_cells & (high_bws_mask == 1)].sum())

    diag = {
        "grid_shape": [int(len(lats)), int(len(lons))],
        "grace_time_span_yr": [round(float(times_yr[0]), 3), round(float(times_yr[-1]), 3)],
        "grace_n_months": int(len(times_yr)),
        "grace_regional_checks_cm_yr": {
            "North_China_Plain_TheilSen": round(ncp_ts, 4),
            "North_China_Plain_OLS": round(ncp_ols, 4),
            "Indo_Gangetic_Plain_TheilSen": round(igp_ts, 4),
            "Indo_Gangetic_Plain_OLS": round(igp_ols, 4),
        },
        "grace_depletion_land_cells_lt_neg0p5": int(grace_fields["grace_gw_depletion_mask"].sum()),
        "grace_depletion_sig_land_cells_p_lt_0p05": int(grace_fields["grace_gw_depletion_sig_mask"].sum()),
        "aqueduct_bws_valid_cells": int(np.isfinite(bws_score).sum()),
        "aqueduct_high_stress_cells_ge_3": int(high_bws_mask.sum()),
        "mangrove_excluded_pixels_total": int(mangrove_exclusion_mask.sum()),
        "mangrove_pixels_imta_cap_sum_km2": float(A_imta_cap_km2[mangrove_exclusion_mask == 1].sum()),
        "coastal_belt_pixels": int(coastal_belt_mask.sum()),
        "global_A_imta_cap_total_km2": round(float(A_imta_cap_km2.sum()), 2),
        "global_A_imta_saline_only_total_km2": round(float(A_imta_saline_only_km2.sum()), 2),
        "global_pond_area_km2": round(float(pond_area_km2.sum()), 2),
        "pond_area_in_grace_gw_depletion_km2": round(pond_in_gw_depl_km2, 2),
        "pond_area_in_grace_gw_depletion_pct": round(100.0 * pond_in_gw_depl_km2 / float(pond_area_km2.sum()), 2),
        "pond_area_in_high_bws_km2": round(pond_in_high_bws_km2, 2),
        "pond_area_in_high_bws_pct": round(100.0 * pond_in_high_bws_km2 / float(pond_area_km2.sum()), 2),
    }
    OUT_DIAG.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("\n" + "=" * 84)
    print("PHASE V4.1 TASK B — GLOBAL 0.25 DEG HYDRO-LAND CONSTRAINTS SUMMARY")
    print("=" * 84)
    print(f"Output NetCDF           : {OUT_NC} (shape={diag['grid_shape']})")
    print(f"GRACE span              : {diag['grace_time_span_yr'][0]}–{diag['grace_time_span_yr'][1]} (n={diag['grace_n_months']})")
    print(f"North China Plain dTWS  : Theil-Sen={ncp_ts:.3f} | OLS={ncp_ols:.3f} cm H2O yr-1")
    print(f"Indo-Gangetic Plain dTWS: Theil-Sen={igp_ts:.3f} | OLS={igp_ols:.3f} cm H2O yr-1")
    print(
        f"Aquaculture in GW funnel: {pond_in_gw_depl_km2:,.1f} km2 "
        f"({diag['pond_area_in_grace_gw_depletion_pct']:.1f}% of global ponds)"
    )
    print(
        f"Aquaculture in High BWS : {pond_in_high_bws_km2:,.1f} km2 "
        f"({diag['pond_area_in_high_bws_pct']:.1f}% of global ponds)"
    )
    print(
        f"Zero-mangrove guarantee : {diag['mangrove_excluded_pixels_total']:,} mangrove pixels -> "
        f"sum(A_imta_cap_km2) = {diag['mangrove_pixels_imta_cap_sum_km2']:.6f} km2"
    )
    print(
        f"Global coastal IMTA cap : {diag['global_A_imta_cap_total_km2']:,.1f} km2 "
        f"(strict saline/bare-only subset: {diag['global_A_imta_saline_only_total_km2']:,.1f} km2)"
    )
    print("=" * 84)


if __name__ == "__main__":
    main()
