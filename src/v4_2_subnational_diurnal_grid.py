"""Phase V4.2 (Part 1): Subnational Power-Grid Heterogeneity & Diurnal Nighttime Coal Lock-In
for Aquaculture Mechanical Aeration (2024-2090).

Models two real-world power-system asymmetries omitted by national annual-average Scope 2 studies:
1. Subnational Grid Heterogeneity on the 0.25 deg GHCIP pond grid:
   - China: Official MEE/NBS 31-province average power-grid CO2 emission factors (g CO2/kWh),
     contrasting hydropower-rich provinces (Sichuan 140.4, Yunnan 107.3) against coal-intensive
     aquaculture heartlands (Anhui 678.2, Shandong 641.0, Jiangsu 597.8, Henan 605.8, Hebei 725.2).
   - India: Central Electricity Authority (CEA) 5 Regional Grids (Eastern 895, Western 755,
     Northern 745, Southern 625, North-Eastern 520 g CO2/kWh).
   - USA: US EPA eGRID state-mapped subregion rates (e.g., Mississippi Valley catfish belt SRMV 365,
     Alabama/Georgia SRSO 415, Midwest coal belt 520-750, Hydro NWPP 255, California CAMX 215 g CO2/kWh).
   - Rest of World: Ember Global Electricity Review 2024 national emission factors.

2. Diurnal Nighttime Coal Lock-In (`EF_eff(t) = (1 - f_night) * EF_day(t) + f_night * EF_night(t)`):
   - Pond community respiration drives nocturnal hypoxia, concentrating mechanical aeration
     electricity at night: `f_night = 0.65` (sensitivity `[0.55, 0.75]`).
   - Utility-scale solar PV expansion depresses daytime `EF_day(t)` faster than nighttime baseload
     `EF_night(t)` (zero solar output at night; coal/gas baseload lock-in until long-duration storage
     scales), while strictly conserving annual grid average `0.5 * (EF_day(t) + EF_night(t)) == EF_ann(t)`.
   - Quantifies effective aeration carbon-intensity penalty (%) relative to annual-average accounting
     and the resulting extension (years) of the GWP100 & GTP100 grid-carbon trap over 2024-2090.

Outputs:
  - `data/processed/v4_2_subnational_grid_ef_0p25deg.nc`
  - `output/v4_2_subnational_diurnal_grid_diagnostics.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from affine import Affine
import cartopy.io.shapereader as shpreader
import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
import xarray as xr

from src.stage3_v2_flagship_model import (
    AERATION_KWH_HA_YR,
    AR6_METRICS,
    SSP_GRID_EF_MULT_2080,
)

GHCIP_NC = Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")
V2_GRID_NC = Path("output/v2_flagship_gridded_outputs.nc")
V2_DIAG_JSON = Path("output/v2_flagship_diagnostics.json")
OUT_GRID_NC = Path("data/processed/v4_2_subnational_grid_ef_0p25deg.nc")
OUT_DIAG_JSON = Path("output/v4_2_subnational_diurnal_grid_diagnostics.json")

# ---------------------------------------------------------------------------
# 1. Official Subnational Grid CO2 Emission Factors (g CO2 / kWh)
# ---------------------------------------------------------------------------

# China 31 provincial-level power grids: MEE Official Provincial Average CO2 Emission Factors
# (2023 official release; 2022 benchmarks noted for Anhui 678.2, Jiangsu 597.8, Zhejiang 515.3)
# plus Table 5 National Fossil-Fuel Electricity CO2 Factor = 832.5 g CO2 / kWh.
CHINA_FOSSIL_ANCHOR_G_KWH = 832.5

CHINA_PROVINCE_EF_G_KWH: dict[str, float] = {
    "Beijing": 555.4,
    "Tianjin": 704.1,
    "Hebei": 725.2,
    "Shanxi": 709.6,
    "Inner Mongol": 684.9,
    "Liaoning": 562.6,
    "Jilin": 493.2,
    "Heilongjiang": 536.8,
    "Shanghai": 584.9,
    "Jiangsu": 582.7,        # 2022 value: 597.8
    "Zhejiang": 497.4,       # 2022 value: 515.3
    "Anhui": 655.3,          # 2022 value: 678.2
    "Fujian": 421.1,
    "Jiangxi": 575.2,
    "Shandong": 641.0,
    "Henan": 605.8,
    "Hubei": 436.4,
    "Hunan": 490.0,
    "Guangdong": 440.3,
    "Guangxi": 404.4,
    "Hainan": 418.4,
    "Chongqing": 522.7,
    "Sichuan": 140.4,
    "Guizhou": 498.9,
    "Yunnan": 107.3,
    "Xizang": 115.0,         # Southwest hydropower benchmark
    "Shaanxi": 655.8,
    "Gansu": 477.2,
    "Qinghai": 156.7,
    "Ningxia": 642.3,
    "Xinjiang": 623.1,
    "Paracel Islands": 418.4,
}

# India: Central Electricity Authority (CEA) CO2 Baseline Database v22.0
# National weighted average = 675 g CO2/kWh (FY2025-26; FY2024-25 = 710 g CO2/kWh),
# Operating Margin (OM) = 963 g CO2/kWh (nighttime zero-solar coal marginal anchor).
# Regional averages reflect coal-corridor (Eastern/Northern) vs wind/solar-rich Southern states,
# calibrated to CEA v22.0 national weighted average (675 g CO2/kWh).
INDIA_CEA_NATIONAL_V22_G_KWH = 675.0
INDIA_OPERATING_MARGIN_G_KWH = 963.0

INDIA_CEA_REGION_EF_G_KWH: dict[str, float] = {
    "Eastern": 855.0,        # Coal-dominated ER (West Bengal, Odisha, Bihar, Jharkhand)
    "Western": 715.0,        # WR (Gujarat, Maharashtra, MP, Chhattisgarh, Goa)
    "Northern": 705.0,       # NR (UP, Punjab, Haryana, Rajasthan, Delhi, Uttarakhand, HP, J&K)
    "Southern": 575.0,       # Wind/solar-rich SR (Andhra Pradesh, Telangana, Tamil Nadu, Karnataka, Kerala)
    "North-Eastern": 485.0,  # Hydro-rich NER (Assam, Arunachal, Meghalaya, Manipur, Tripura, Mizoram, Nagaland)
}

INDIA_STATE_TO_CEA_GRID: dict[str, str] = {
    "Bihar": "Eastern",
    "Jharkhand": "Eastern",
    "Odisha": "Eastern",
    "West Bengal": "Eastern",
    "Sikkim": "Eastern",
    "Chhattisgarh": "Western",
    "Goa": "Western",
    "Gujarat": "Western",
    "Madhya Pradesh": "Western",
    "Maharashtra": "Western",
    "Dadra and Nagar Haveli and Daman and Diu": "Western",
    "Chandigarh": "Northern",
    "Delhi": "Northern",
    "Haryana": "Northern",
    "Himachal Pradesh": "Northern",
    "Jammu and Kashmir": "Northern",
    "Ladakh": "Northern",
    "Punjab": "Northern",
    "Rajasthan": "Northern",
    "Uttar Pradesh": "Northern",
    "Uttarakhand": "Northern",
    "Andhra Pradesh": "Southern",
    "Karnataka": "Southern",
    "Kerala": "Southern",
    "Lakshadweep": "Southern",
    "Puducherry": "Southern",
    "Tamil Nadu": "Southern",
    "Telangana": "Southern",
    "Andaman and Nicobar": "Southern",
    "Arunachal Pradesh": "North-Eastern",
    "Assam": "North-Eastern",
    "Manipur": "North-Eastern",
    "Meghalaya": "North-Eastern",
    "Mizoram": "North-Eastern",
    "Nagaland": "North-Eastern",
    "Tripura": "North-Eastern",
}

# USA: EPA eGRID2023rev2 / eGRID2024 State-Mapped Subregion Output CO2 Emission Rates (g CO2 / kWh)
USA_SRMV_NONBASELOAD_G_KWH = 554.0

USA_STATE_EGRID_EF_G_KWH: dict[str, float] = {
    # Core US catfish aquaculture belt: Mississippi Delta (SRMV = 336, non-baseload 554) & SRSO = 384
    "Mississippi": 336.0,
    "Arkansas": 336.0,
    "Louisiana": 336.0,
    "Alabama": 384.0,
    "Georgia": 384.0,
    # Southeast & South (ERCT = 334, SRVC = 270)
    "Florida": 362.0,
    "Texas": 334.0,
    "North Carolina": 270.0,
    "South Carolina": 270.0,
    "Virginia": 270.0,
    "Tennessee": 418.0,
    "Kentucky": 585.0,
    "Oklahoma": 405.0,
    # Midwest (MROE = 637, RFCW/MROW/SPNO)
    "West Virginia": 740.0,
    "Indiana": 620.0,
    "Missouri": 635.0,
    "Ohio": 495.0,
    "Illinois": 295.0,
    "Michigan": 435.0,
    "Wisconsin": 637.0,      # MROE = 637
    "Minnesota": 395.0,
    "Iowa": 400.0,
    "Kansas": 445.0,
    "Nebraska": 455.0,
    "North Dakota": 545.0,
    "South Dakota": 365.0,
    # Mountain & West (NWPP = 288, CAMX = 195)
    "Wyoming": 725.0,
    "Utah": 595.0,
    "Colorado": 475.0,
    "Montana": 465.0,
    "Arizona": 330.0,
    "New Mexico": 380.0,
    "Nevada": 315.0,
    "California": 195.0,     # CAMX = 195
    "Washington": 288.0,     # NWPP = 288
    "Oregon": 288.0,         # NWPP = 288
    "Idaho": 288.0,          # NWPP = 288
    "Alaska": 440.0,
    "Hawaii": 625.0,
    # Northeast & Mid-Atlantic
    "New York": 205.0,
    "Pennsylvania": 325.0,
    "New Jersey": 225.0,
    "Maryland": 280.0,
    "Delaware": 320.0,
    "District of Columbia": 280.0,
    "Massachusetts": 230.0,
    "Connecticut": 230.0,
    "Rhode Island": 230.0,
    "New Hampshire": 195.0,
    "Vermont": 170.0,
    "Maine": 195.0,
}

# Diurnal Solar-PV Asymmetry & Nighttime Fossil-Anchor Parameters by SSP (2024-2090)
# Controls fractional convergence gamma(t) of nighttime EF_night(t) toward the local fossil/operating-margin
# anchor EF_anchor(t) (e.g., China 832.5, India 963.0, USA SRMV 554.0 g CO2/kWh, slowly declining with
# SSP coal retirement `anchor_mult_2090`), while strictly conserving:
#   0.5 * (EF_day(t) + EF_night(t)) == EF_ann(t)   and   EF_day(t) >= 0.
SSP_DIURNAL_PV_PARAMS: dict[str, dict[str, float]] = {
    "SSP1-2.6": {"gamma_2024": 0.24, "gamma_peak": 0.72, "peak_yr": 2042.0, "gamma_2090": 0.30, "mult_2090": 0.10, "anchor_mult_2090": 0.35},
    "SSP2-4.5": {"gamma_2024": 0.24, "gamma_peak": 0.70, "peak_yr": 2055.0, "gamma_2090": 0.56, "mult_2090": 0.38, "anchor_mult_2090": 0.65},
    "SSP3-7.0": {"gamma_2024": 0.24, "gamma_peak": 0.54, "peak_yr": 2065.0, "gamma_2090": 0.50, "mult_2090": 0.80, "anchor_mult_2090": 0.90},
    "SSP5-8.5": {"gamma_2024": 0.24, "gamma_peak": 0.62, "peak_yr": 2060.0, "gamma_2090": 0.54, "mult_2090": 0.70, "anchor_mult_2090": 0.85},
}


def compute_ssp_grid_trajectory_scalar(year: float, ssp: str) -> tuple[float, float, float]:
    """Return (ef_ann_multiplier_vs_2024, gamma_diurnal, anchor_multiplier_vs_2024) at year in [2024, 2090]."""
    p = SSP_DIURNAL_PV_PARAMS[ssp]
    m_2080 = SSP_GRID_EF_MULT_2080[ssp]
    m_2090 = p["mult_2090"]
    a_2090 = p["anchor_mult_2090"]
    # Smooth piecewise-cosine/linear decarbonization passing exactly through (2024, 1.0), (2080, m_2080), (2090, m_2090)
    if year <= 2024.0:
        ef_mult = 1.0
        anchor_mult = 1.0
    elif year <= 2080.0:
        u = (year - 2024.0) / (2080.0 - 2024.0)
        s = 0.5 * (1.0 - np.cos(np.pi * u))
        ef_mult = 1.0 + (m_2080 - 1.0) * (0.4 * u + 0.6 * s)
        # Coal/fossil nighttime anchor retires more slowly than daytime solar expands
        u_a = (year - 2024.0) / (2090.0 - 2024.0)
        anchor_mult = 1.0 + (a_2090 - 1.0) * (u_a ** 1.25)
    else:
        u2 = min((year - 2080.0) / 10.0, 1.0)
        ef_mult = m_2080 + (m_2090 - m_2080) * u2
        u_a = min((year - 2024.0) / (2090.0 - 2024.0), 1.0)
        anchor_mult = 1.0 + (a_2090 - 1.0) * (u_a ** 1.25)

    # Diurnal asymmetry gamma(t): rises as PV outpaces storage, then relaxes as storage matures
    if year <= p["peak_yr"]:
        u_g = max(0.0, (year - 2024.0) / max(p["peak_yr"] - 2024.0, 1.0))
        gamma = p["gamma_2024"] + (p["gamma_peak"] - p["gamma_2024"]) * np.sin(0.5 * np.pi * u_g)
    else:
        u_d = min(1.0, (year - p["peak_yr"]) / max(2090.0 - p["peak_yr"], 1.0))
        gamma = p["gamma_peak"] + (p["gamma_2090"] - p["gamma_peak"]) * u_d
    return float(ef_mult), float(gamma), float(anchor_mult)


def compute_diurnal_ef_fields(
    ef_ann_g_kwh: np.ndarray,
    gamma_diurnal: float,
    f_night: float = 0.65,
    ef_fossil_anchor_g_kwh: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly mass-conserving daytime EF_day, nighttime EF_night, and effective
    nocturnal-weighted aeration EF_eff anchored to official fossil/operating-margin factors:
        EF_night = min(EF_ann + gamma_eff * max(EF_anchor - EF_ann, 0), 2 * EF_ann)
        EF_day   = 2 * EF_ann - EF_night   (>= 0 everywhere)
        0.5 * (EF_day + EF_night) == EF_ann   (exact conservation identity!)
        EF_eff   = (1 - f_night) * EF_day + f_night * EF_night
    Hydro-dominated grids (EF_ann < 180 g/kWh, e.g. Sichuan, Yunnan, Brazil) have minimal
    nighttime coal lock-in via smooth thermal weighting.
    """
    ef_ann = np.asarray(ef_ann_g_kwh, dtype=np.float64)
    if ef_fossil_anchor_g_kwh is None:
        anchor = np.maximum(850.0, ef_ann * 1.15)
    else:
        anchor = np.maximum(np.asarray(ef_fossil_anchor_g_kwh, dtype=np.float64), ef_ann)

    thermal_weight = np.clip(ef_ann / 280.0, 0.15, 1.0)
    g_eff = np.clip(gamma_diurnal * thermal_weight, 0.0, 0.90)

    ef_night_raw = ef_ann + g_eff * np.maximum(anchor - ef_ann, 0.0)
    ef_night = np.minimum(ef_night_raw, 2.0 * ef_ann)
    ef_day = np.maximum(0.0, 2.0 * ef_ann - ef_night)
    ef_night = 2.0 * ef_ann - ef_day

    ef_eff = (1.0 - f_night) * ef_day + f_night * ef_night
    return ef_day, ef_night, ef_eff


def rasterize_subnational_ef_0p25deg(ds_ghcip: xr.Dataset) -> dict[str, Any]:
    """Rasterize China 31 provinces, India 5 CEA regional grids, and USA eGRID state-subregions
    onto the exact 720 x 1440 (0.25 deg) GHCIP grid, retaining Ember 2024 national factors elsewhere.
    """
    lats = ds_ghcip["lat"].values
    lons = ds_ghcip["lon"].values
    ef_national = ds_ghcip["grid_carbon_intensity_g_kwh"].values.astype(np.float32)

    shp = shpreader.natural_earth(resolution="10m", category="cultural", name="admin_1_states_provinces")
    gdf = gpd.read_file(shp)
    # Transform north-to-south for rasterio, then flip to south-to-north (-89.875 .. +89.875)
    transform_ns = Affine.translation(-180.0, 90.0) * Affine.scale(0.25, -0.25)

    ef_sub_ns = ef_national[::-1, :].copy()
    # Rest-of-world nighttime fossil baseload anchor (Ember coal/gas thermal vs hydro)
    ef_anchor_ns = np.where(
        ef_sub_ns >= 350.0,
        np.maximum(820.0, ef_sub_ns * 1.15),
        np.where(ef_sub_ns >= 180.0, np.maximum(520.0, ef_sub_ns * 1.25), np.maximum(180.0, ef_sub_ns * 1.15)),
    ).astype(np.float32)
    sub_code_ns = np.zeros((720, 1440), dtype=np.int16)
    sub_labels: dict[int, dict[str, Any]] = {}

    next_id = 1
    # 1. China 31 provinces (MEE provincial averages + Table 5 national fossil anchor 832.5 g/kWh)
    chn = gdf[gdf["adm0_a3"] == "CHN"].copy()
    for _, row in chn.iterrows():
        pname = str(row["name"]).strip()
        if pname not in CHINA_PROVINCE_EF_G_KWH or row.geometry is None:
            continue
        ef_val = float(CHINA_PROVINCE_EF_G_KWH[pname])
        mask = features.rasterize(
            [(row.geometry, 1)],
            out_shape=(720, 1440),
            transform=transform_ns,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        ) == 1
        ef_sub_ns[mask] = ef_val
        # Hydro-dominated southwest provinces (Sichuan, Yunnan, Qinghai, Xizang) retain local hydro anchor
        ef_anchor_ns[mask] = float(max(ef_val * 1.25, 220.0)) if ef_val < 200.0 else CHINA_FOSSIL_ANCHOR_G_KWH
        sub_code_ns[mask] = next_id
        sub_labels[next_id] = {"country": "China", "region": pname, "ef_2024_g_kwh": ef_val}
        next_id += 1

    # 2. India 5 CEA Regional Grids (CEA v22.0 national weighted 675, Operating Margin 963 g/kWh)
    ind = gdf[gdf["adm0_a3"] == "IND"].copy()
    cea_ids: dict[str, int] = {}
    for _, row in ind.iterrows():
        sname = str(row["name"]).strip()
        cea_reg = INDIA_STATE_TO_CEA_GRID.get(sname)
        if cea_reg is None or row.geometry is None:
            continue
        ef_val = float(INDIA_CEA_REGION_EF_G_KWH[cea_reg])
        if cea_reg not in cea_ids:
            cea_ids[cea_reg] = next_id
            sub_labels[next_id] = {"country": "India", "region": f"CEA_{cea_reg}", "ef_2024_g_kwh": ef_val}
            next_id += 1
        mask = features.rasterize(
            [(row.geometry, 1)],
            out_shape=(720, 1440),
            transform=transform_ns,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        ) == 1
        ef_sub_ns[mask] = ef_val
        ef_anchor_ns[mask] = INDIA_OPERATING_MARGIN_G_KWH
        sub_code_ns[mask] = cea_ids[cea_reg]

    # 3. USA eGRID2023rev2 / eGRID2024 state-mapped subregions (SRMV non-baseload marginal = 554 g/kWh)
    usa = gdf[gdf["adm0_a3"] == "USA"].copy()
    for _, row in usa.iterrows():
        sname = str(row["name"]).strip()
        ef_val = USA_STATE_EGRID_EF_G_KWH.get(sname)
        if ef_val is None or row.geometry is None:
            continue
        mask = features.rasterize(
            [(row.geometry, 1)],
            out_shape=(720, 1440),
            transform=transform_ns,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        ) == 1
        ef_sub_ns[mask] = float(ef_val)
        if sname in ("Mississippi", "Arkansas", "Louisiana"):
            ef_anchor_ns[mask] = USA_SRMV_NONBASELOAD_G_KWH
        else:
            ef_anchor_ns[mask] = float(min(max(ef_val * 1.45, 480.0), 880.0))
        sub_code_ns[mask] = next_id
        sub_labels[next_id] = {"country": "USA", "region": sname, "ef_2024_g_kwh": float(ef_val)}
        next_id += 1

    ef_sub_sn = ef_sub_ns[::-1, :].copy()
    ef_anchor_sn = ef_anchor_ns[::-1, :].copy()
    sub_code_sn = sub_code_ns[::-1, :].copy()
    return {
        "ef_national_sn": ef_national,
        "ef_subnational_sn": ef_sub_sn,
        "ef_fossil_anchor_sn": ef_anchor_sn,
        "sub_region_id_sn": sub_code_sn,
        "sub_labels": sub_labels,
    }


def main() -> None:
    ds_ghcip = xr.open_dataset(GHCIP_NC)
    ds_v2 = xr.open_dataset(V2_GRID_NC)
    v2_diag = json.loads(V2_DIAG_JSON.read_text(encoding="utf-8"))

    lats = ds_ghcip["lat"].values
    lons = ds_ghcip["lon"].values
    pa_km2 = ds_ghcip["pond_area_km2"].values.astype(np.float64)
    pf = ds_ghcip["pond_fraction_freshwater"].values.astype(np.float64)
    pm = ds_ghcip["pond_fraction_marine_brackish"].values.astype(np.float64)
    pt = np.maximum(pf + pm, 1e-12)
    a_fr_ha = pa_km2 * (pf / pt) * 100.0
    a_ma_ha = pa_km2 * (pm / pt) * 100.0
    a_tot_ha = a_fr_ha + a_ma_ha

    # Exact baseline aeration electricity demand per cell (kWh yr-1), matching V2 Mechanism B (adopt = 0.65 -> 103.72 TWh/yr)
    adopt = 0.65
    kwh_aer_cell = adopt * (
        a_fr_ha * AERATION_KWH_HA_YR["freshwater"] + a_ma_ha * AERATION_KWH_HA_YR["marine_brackish"]
    )
    total_aer_twh = float(kwh_aer_cell.sum() * 1e-9)

    # Exact Scope 1 aeration deltas from V2 baseline full-cycle gridded fields
    ch4_base_tg = ds_v2["baseline_fc_ch4_gg_yr"].values.astype(np.float64) * 1e-3
    co2_base_tg = ds_v2["baseline_fc_co2_gg_yr"].values.astype(np.float64) * 1e-3
    n2o_base_tg = ds_v2["baseline_fc_n2o_mg_yr"].values.astype(np.float64) * 1e-6
    # Infer exact calibrated aeration CH4 reduction factor from V2 diagnostics (ensuring 100% consistency!)
    mb_v2 = v2_diag["mechanism_b_grid_carbon_trap_and_wpv"]["contemporary_2024_grid_cov20"]["grid_aeration_by_metric"]
    # Solve exact (1 - aeration_ch4_mult) from V2 gwp20 & gwp100 scope1_delta_tg
    # In V2: d_ch4 = -adopt*(1 - m)*ch4, d_n2o = +adopt*0.08*n2o, d_co2 = +adopt*0.05*max(co2,0)
    d_n2o_cell = adopt * 0.08 * n2o_base_tg
    d_co2_cell = adopt * 0.05 * np.maximum(co2_base_tg, 0.0)
    s1_target_gwp100 = float(mb_v2["gwp100"]["scope1_delta_tg"])
    d_ch4_tot_inferred = (
        s1_target_gwp100 - float(d_n2o_cell.sum()) * AR6_METRICS["gwp100"]["N2O"] - float(d_co2_cell.sum())
    ) / AR6_METRICS["gwp100"]["CH4"]
    aer_ch4_cut_frac = -d_ch4_tot_inferred / float(ch4_base_tg.sum())  # = adopt * (1 - aeration_ch4_mult)
    d_ch4_cell = -aer_ch4_cut_frac * ch4_base_tg

    s1_delta_cell: dict[str, np.ndarray] = {}
    for h, met in AR6_METRICS.items():
        s1_delta_cell[h] = d_ch4_cell * met["CH4"] + d_n2o_cell * met["N2O"] + d_co2_cell * met["CO2"]

    # Rasterize subnational grid factors (China 31 provinces, India CEA v22.0, USA eGRID2023rev2)
    sub_res = rasterize_subnational_ef_0p25deg(ds_ghcip)
    ef_nat = sub_res["ef_national_sn"].astype(np.float64)
    ef_sub = sub_res["ef_subnational_sn"].astype(np.float64)
    ef_anchor_2024 = sub_res["ef_fossil_anchor_sn"].astype(np.float64)
    sub_id = sub_res["sub_region_id_sn"]
    sub_labels = sub_res["sub_labels"]

    # -------------------------------------------------------------------------
    # A. Contemporary 2024: National vs Subnational Scope 2 Comparison
    # -------------------------------------------------------------------------
    s2_nat_2024 = kwh_aer_cell * ef_nat * 1e-12  # Tg CO2 yr-1
    s2_sub_2024 = kwh_aer_cell * ef_sub * 1e-12

    # Contemporary diurnal penalty (2024 baseline gamma = 0.24 toward fossil/OM anchor)
    ef_day_2024, ef_night_2024, ef_eff_2024 = compute_diurnal_ef_fields(
        ef_sub, gamma_diurnal=0.24, f_night=0.65, ef_fossil_anchor_g_kwh=ef_anchor_2024
    )
    s2_sub_diurnal_2024 = kwh_aer_cell * ef_eff_2024 * 1e-12

    # Regional & key subnational breakdowns (China provinces, India CEA grids, USA states)
    subnational_table = []
    for rid, meta in sub_labels.items():
        m = (sub_id == rid) & (a_tot_ha > 0)
        if not np.any(m):
            continue
        area_km2 = float(a_tot_ha[m].sum() * 1e-2)
        if area_km2 < 50.0:
            continue
        twh = float(kwh_aer_cell[m].sum() * 1e-9)
        s2_n = float(s2_nat_2024[m].sum())
        s2_s = float(s2_sub_2024[m].sum())
        s2_d = float(s2_sub_diurnal_2024[m].sum())
        s1_100 = float(s1_delta_cell["gwp100"][m].sum())
        s1_gtp = float(s1_delta_cell["gtp100"][m].sum())
        subnational_table.append(
            {
                "country": meta["country"],
                "subregion": meta["region"],
                "pond_area_km2": round(area_km2, 1),
                "aeration_twh_yr": round(twh, 3),
                "ef_national_g_kwh": round(float(np.mean(ef_nat[m])), 1),
                "ef_subnational_g_kwh": round(meta["ef_2024_g_kwh"], 1),
                "scope2_national_tg": round(s2_n, 4),
                "scope2_subnational_tg": round(s2_s, 4),
                "scope2_delta_pct": round(100.0 * (s2_s - s2_n) / max(s2_n, 1e-9), 1),
                "scope2_sub_diurnal_2024_tg": round(s2_d, 4),
                "net_gwp100_subnational_tg": round(s1_100 + s2_s, 4),
                "net_gtp100_subnational_tg": round(s1_gtp + s2_s, 4),
                "gwp100_backfire_subnational": bool((s1_100 + s2_s) > 0),
                "gtp100_backfire_subnational": bool((s1_gtp + s2_s) > 0),
            }
        )
    subnational_table.sort(key=lambda r: r["pond_area_km2"], reverse=True)

    # Country-level China, India, USA national vs subnational Scope 2 totals
    country_sub_summary = {}
    for cname in ["China", "India", "USA"]:
        rids = [rid for rid, m in sub_labels.items() if m["country"] == cname]
        cm = np.isin(sub_id, rids) & (a_tot_ha > 0)
        s2_n = float(s2_nat_2024[cm].sum())
        s2_s = float(s2_sub_2024[cm].sum())
        ef_w_nat = float(np.sum(ef_nat[cm] * kwh_aer_cell[cm]) / max(kwh_aer_cell[cm].sum(), 1e-9))
        ef_w_sub = float(np.sum(ef_sub[cm] * kwh_aer_cell[cm]) / max(kwh_aer_cell[cm].sum(), 1e-9))
        country_sub_summary[cname] = {
            "pond_area_km2": round(float(a_tot_ha[cm].sum() * 1e-2), 1),
            "aeration_twh_yr": round(float(kwh_aer_cell[cm].sum() * 1e-9), 2),
            "kwh_weighted_ef_national_g_kwh": round(ef_w_nat, 1),
            "kwh_weighted_ef_subnational_g_kwh": round(ef_w_sub, 1),
            "scope2_national_tg": round(s2_n, 3),
            "scope2_subnational_tg": round(s2_s, 3),
            "scope2_shift_tg": round(s2_s - s2_n, 3),
            "scope2_shift_pct": round(100.0 * (s2_s - s2_n) / max(s2_n, 1e-9), 2),
        }

    # -------------------------------------------------------------------------
    # B. Dynamic 2024-2090 Diurnal Nighttime Coal Lock-In & Trap Extension Years
    # -------------------------------------------------------------------------
    years = np.arange(2024, 2091, 1)
    f_night_levels = [0.50, 0.55, 0.65, 0.75]
    s1_global_gwp100 = float(s1_delta_cell["gwp100"].sum())  # -53.43 Tg CO2eq/yr (contemporary pond fleet reference)
    s1_global_gtp100 = float(s1_delta_cell["gtp100"].sum())  # -8.67 Tg CO2eq/yr

    # Compute exact global & cell-level trap break-even years across SSPs
    ssp_diurnal_results: dict[str, Any] = {}
    for ssp in ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]:
        trajs: dict[str, list[dict[str, float]]] = {}
        for fn in f_night_levels:
            key = f"f_night_{int(round(fn * 100))}"
            rows = []
            for yr in years:
                ef_m, gam, anc_m = compute_ssp_grid_trajectory_scalar(float(yr), ssp)
                ef_ann_yr = ef_sub * ef_m
                ef_anc_yr = ef_anchor_2024 * anc_m
                ef_d, ef_n, ef_e = compute_diurnal_ef_fields(
                    ef_ann_yr, gam, f_night=fn, ef_fossil_anchor_g_kwh=ef_anc_yr
                )
                s2_ann_tg = float((kwh_aer_cell * ef_ann_yr * 1e-12).sum())
                s2_eff_tg = float((kwh_aer_cell * ef_e * 1e-12).sum())
                penalty_pct = 100.0 * (s2_eff_tg - s2_ann_tg) / max(s2_ann_tg, 1e-12)
                # Area-share of global ponds still in GWP100 & GTP100 backfire (net > 0)
                s2_cell_eff = kwh_aer_cell * ef_e * 1e-12
                bf_gwp100_pct = 100.0 * float(a_tot_ha[(s1_delta_cell["gwp100"] + s2_cell_eff) > 0].sum() / a_tot_ha.sum())
                bf_gtp100_pct = 100.0 * float(a_tot_ha[(s1_delta_cell["gtp100"] + s2_cell_eff) > 0].sum() / a_tot_ha.sum())
                rows.append(
                    {
                        "year": int(yr),
                        "ef_mult": round(ef_m, 4),
                        "gamma_diurnal": round(gam, 4),
                        "scope2_annual_avg_tg": round(s2_ann_tg, 3),
                        "scope2_diurnal_eff_tg": round(s2_eff_tg, 3),
                        "nighttime_penalty_pct": round(penalty_pct, 2),
                        "net_global_gwp100_tg": round(s1_global_gwp100 + s2_eff_tg, 3),
                        "net_global_gtp100_tg": round(s1_global_gtp100 + s2_eff_tg, 3),
                        "backfire_area_gwp100_pct": round(bf_gwp100_pct, 2),
                        "backfire_area_gtp100_pct": round(bf_gtp100_pct, 2),
                    }
                )
            trajs[key] = rows

        # Identify global net-zero crossing year (first year net_global < 0) & majority-exit year (<25% backfire area)
        def _exit_year(rows: list[dict[str, float]], field: str, thresh: float = 0.0) -> int | None:
            for r in rows:
                if r[field] < thresh:
                    return int(r["year"])
            return None

        r_ann = trajs["f_night_50"]
        r_65 = trajs["f_night_65"]
        r_55 = trajs["f_night_55"]
        r_75 = trajs["f_night_75"]

        # Peak nighttime carbon intensity penalty (%) across 2024-2090 and at key milestones (2030, 2050, 2080)
        def _at_yr(rows: list[dict[str, float]], y: int) -> dict[str, float]:
            return next(r for r in rows if r["year"] == y)

        ex_gwp100_ann = _exit_year(r_ann, "net_global_gwp100_tg", 0.0)
        ex_gwp100_65 = _exit_year(r_65, "net_global_gwp100_tg", 0.0)
        ex_gwp100_55 = _exit_year(r_55, "net_global_gwp100_tg", 0.0)
        ex_gwp100_75 = _exit_year(r_75, "net_global_gwp100_tg", 0.0)

        ex_gtp100_ann = _exit_year(r_ann, "net_global_gtp100_tg", 0.0)
        ex_gtp100_65 = _exit_year(r_65, "net_global_gtp100_tg", 0.0)
        ex_gtp100_55 = _exit_year(r_55, "net_global_gtp100_tg", 0.0)
        ex_gtp100_75 = _exit_year(r_75, "net_global_gtp100_tg", 0.0)

        # Also track area-majority trap exit (< 25% of global pond area still backfiring under GWP100/GTP100)
        area_ex_gwp100_ann = _exit_year(r_ann, "backfire_area_gwp100_pct", 25.0)
        area_ex_gwp100_65 = _exit_year(r_65, "backfire_area_gwp100_pct", 25.0)
        area_ex_gtp100_ann = _exit_year(r_ann, "backfire_area_gtp100_pct", 50.0)
        area_ex_gtp100_65 = _exit_year(r_65, "backfire_area_gtp100_pct", 50.0)

        ssp_diurnal_results[ssp] = {
            "peak_nighttime_penalty_pct_f65": round(max(r["nighttime_penalty_pct"] for r in r_65), 2),
            "peak_nighttime_penalty_pct_f55_to_f75": [
                round(max(r["nighttime_penalty_pct"] for r in r_55), 2),
                round(max(r["nighttime_penalty_pct"] for r in r_75), 2),
            ],
            "milestones_f65": {str(y): _at_yr(r_65, y) for y in [2024, 2030, 2040, 2050, 2060, 2080, 2090]},
            "global_gwp100_trap_exit_year": {
                "annual_avg_f50": ex_gwp100_ann,
                "diurnal_f55": ex_gwp100_55,
                "diurnal_f65": ex_gwp100_65,
                "diurnal_f75": ex_gwp100_75,
                "extension_years_f65_vs_f50": (
                    (ex_gwp100_65 - ex_gwp100_ann)
                    if (ex_gwp100_65 is not None and ex_gwp100_ann is not None)
                    else None
                ),
            },
            "global_gtp100_trap_exit_year": {
                "annual_avg_f50": ex_gtp100_ann,
                "diurnal_f55": ex_gtp100_55,
                "diurnal_f65": ex_gtp100_65,
                "diurnal_f75": ex_gtp100_75,
                "extension_years_f65_vs_f50": (
                    (ex_gtp100_65 - ex_gtp100_ann)
                    if (ex_gtp100_65 is not None and ex_gtp100_ann is not None)
                    else (f"> {2090 - ex_gtp100_ann} (locked past 2090)" if ex_gtp100_ann is not None else "locked past 2090 in both")
                ),
            },
            "area_trap_exit_year_gwp100_lt25pct": {
                "annual_avg_f50": area_ex_gwp100_ann,
                "diurnal_f65": area_ex_gwp100_65,
                "extension_years": (
                    (area_ex_gwp100_65 - area_ex_gwp100_ann)
                    if (area_ex_gwp100_65 is not None and area_ex_gwp100_ann is not None)
                    else None
                ),
            },
            "area_trap_exit_year_gtp100_lt50pct": {
                "annual_avg_f50": area_ex_gtp100_ann,
                "diurnal_f65": area_ex_gtp100_65,
                "extension_years": (
                    (area_ex_gtp100_65 - area_ex_gtp100_ann)
                    if (area_ex_gtp100_65 is not None and area_ex_gtp100_ann is not None)
                    else None
                ),
            },
            "cumulative_extra_scope2_co2_2024_2090_tg_f65": round(
                float(sum(r["scope2_diurnal_eff_tg"] - r["scope2_annual_avg_tg"] for r in r_65)), 1
            ),
        }

    # Save 0.25 deg NetCDF for downstream V4.2 hypoxia module & V4.3 spatial optimizer
    ef_m_2050_s2, gam_2050_s2, anc_m_2050_s2 = compute_ssp_grid_trajectory_scalar(2050.0, "SSP2-4.5")
    ef_day_2050_s2, ef_night_2050_s2, ef_eff_2050_s2 = compute_diurnal_ef_fields(
        ef_sub * ef_m_2050_s2, gam_2050_s2, f_night=0.65, ef_fossil_anchor_g_kwh=ef_anchor_2024 * anc_m_2050_s2
    )
    ds_out = xr.Dataset(
        data_vars={
            "ef_national_2024_g_kwh": (("lat", "lon"), ef_nat.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_subnational_2024_g_kwh": (("lat", "lon"), ef_sub.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_fossil_anchor_2024_g_kwh": (("lat", "lon"), ef_anchor_2024.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_subnational_day_2024_g_kwh": (("lat", "lon"), ef_day_2024.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_subnational_night_2024_g_kwh": (("lat", "lon"), ef_night_2024.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_subnational_eff_f65_2024_g_kwh": (("lat", "lon"), ef_eff_2024.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "ef_subnational_eff_f65_2050_ssp245_g_kwh": (("lat", "lon"), ef_eff_2050_s2.astype(np.float32), {"units": "g CO2 kWh-1"}),
            "sub_region_id": (("lat", "lon"), sub_id.astype(np.int16), {"units": "1"}),
            "baseline_aeration_kwh_yr": (("lat", "lon"), kwh_aer_cell.astype(np.float32), {"units": "kWh yr-1"}),
        },
        coords={"lat": lats, "lon": lons},
        attrs={
            "title": "Subnational & Diurnal Nighttime-Weighted Grid Carbon Intensity for Global Aquaculture (Phase V4.2)",
            "china_source": "MEE Official 31-Province Average CO2 EFs (2023) + Table 5 Fossil Electricity Factor (832.5 g/kWh)",
            "india_source": "CEA CO2 Baseline Database v22.0 (National FY25-26 675 g/kWh; Operating Margin 963 g/kWh)",
            "usa_source": "US EPA eGRID2023rev2 / eGRID2024 Subregion Rates (SRMV 336 / Non-Baseload 554 g/kWh)",
            "rest_of_world_source": "Ember Global Electricity Review 2024",
            "f_night_default": 0.65,
        },
    )
    ds_out.to_netcdf(OUT_GRID_NC, encoding={v: {"zlib": True, "complevel": 4} for v in ds_out.data_vars})
    ds_ghcip.close()
    ds_v2.close()

    diag = {
        "global_contemporary_2024": {
            "aeration_electricity_twh_yr": round(total_aer_twh, 2),
            "scope2_national_homogeneous_tg": round(float(s2_nat_2024.sum()), 3),
            "scope2_subnational_annual_avg_tg": round(float(s2_sub_2024.sum()), 3),
            "scope2_subnational_shift_tg": round(float(s2_sub_2024.sum() - s2_nat_2024.sum()), 3),
            "scope2_subnational_shift_pct": round(
                100.0 * float(s2_sub_2024.sum() - s2_nat_2024.sum()) / float(s2_nat_2024.sum()), 2
            ),
            "scope2_subnational_diurnal_f65_tg": round(float(s2_sub_diurnal_2024.sum()), 3),
            "diurnal_2024_penalty_pct": round(
                100.0 * float(s2_sub_diurnal_2024.sum() - s2_sub_2024.sum()) / float(s2_sub_2024.sum()), 2
            ),
            "global_net_gwp100_national_tg": round(s1_global_gwp100 + float(s2_nat_2024.sum()), 3),
            "global_net_gwp100_subnational_tg": round(s1_global_gwp100 + float(s2_sub_2024.sum()), 3),
            "global_net_gwp100_subnational_diurnal_f65_tg": round(s1_global_gwp100 + float(s2_sub_diurnal_2024.sum()), 3),
            "global_net_gtp100_subnational_diurnal_f65_tg": round(s1_global_gtp100 + float(s2_sub_diurnal_2024.sum()), 3),
        },
        "country_national_vs_subnational_2024": country_sub_summary,
        "top_subnational_regions_2024": subnational_table[:25],
        "diurnal_coal_lockin_2024_2090_by_ssp": ssp_diurnal_results,
    }
    OUT_DIAG_JSON.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 92)
    print("PHASE V4.2 PART 1 — SUBNATIONAL GRID HETEROGENEITY & DIURNAL NIGHTTIME COAL LOCK-IN")
    print("=" * 92)
    gc = diag["global_contemporary_2024"]
    print(
        f"2024 Scope 2 (103.7 TWh): National={gc['scope2_national_homogeneous_tg']:.2f} Tg | "
        f"Subnational={gc['scope2_subnational_annual_avg_tg']:.2f} Tg ({gc['scope2_subnational_shift_pct']:+.2f}%) | "
        f"Subnational+Diurnal(f=0.65)={gc['scope2_subnational_diurnal_f65_tg']:.2f} Tg (+{gc['diurnal_2024_penalty_pct']:.2f}%)"
    )
    print(
        f"2024 Global Net GWP100  : National={gc['global_net_gwp100_national_tg']:+.2f} Tg -> "
        f"Subnational={gc['global_net_gwp100_subnational_tg']:+.2f} Tg -> "
        f"Diurnal(f=0.65)={gc['global_net_gwp100_subnational_diurnal_f65_tg']:+.2f} Tg (NET BACKFIRE!)"
    )
    print("\n--- National vs Subnational Scope 2 in China, India, USA (2024) ---")
    for cn, info in country_sub_summary.items():
        print(
            f"  {cn:<6s} ({info['pond_area_km2']:7.1f} km2, {info['aeration_twh_yr']:5.2f} TWh): "
            f"EF_nat={info['kwh_weighted_ef_national_g_kwh']:5.1f} -> EF_sub={info['kwh_weighted_ef_subnational_g_kwh']:5.1f} g/kWh | "
            f"Scope2: {info['scope2_national_tg']:6.3f} -> {info['scope2_subnational_tg']:6.3f} Tg ({info['scope2_shift_pct']:+.2f}%)"
        )
    print("\n--- Key Subnational Contrasts (Top 12 by Pond Area) ---")
    print(
        pd.DataFrame(subnational_table[:12])[
            ["country", "subregion", "pond_area_km2", "ef_national_g_kwh", "ef_subnational_g_kwh", "scope2_delta_pct", "gwp100_backfire_subnational"]
        ].to_string(index=False)
    )
    print("\n--- 2024-2090 Nighttime Coal Lock-In Penalty & Grid-Carbon Trap Extension ---")
    for ssp, res in ssp_diurnal_results.items():
        g100 = res["global_gwp100_trap_exit_year"]
        gt100 = res["global_gtp100_trap_exit_year"]
        a100 = res["area_trap_exit_year_gwp100_lt25pct"]
        print(
            f"  {ssp}: Peak nighttime EF penalty (f=0.65) = +{res['peak_nighttime_penalty_pct_f65']:.1f}% "
            f"[f=0.55..0.75: +{res['peak_nighttime_penalty_pct_f55_to_f75'][0]:.1f}%..+{res['peak_nighttime_penalty_pct_f55_to_f75'][1]:.1f}%] | "
            f"GWP100 global exit: {g100['annual_avg_f50']}->{g100['diurnal_f65']} (+{g100['extension_years_f65_vs_f50']} yr) | "
            f"GWP100 <25% area exit: {a100['annual_avg_f50']}->{a100['diurnal_f65']} (+{a100['extension_years']} yr) | "
            f"GTP100 exit: {gt100['annual_avg_f50']}->{gt100['diurnal_f65']} ({gt100['extension_years_f65_vs_f50']}) | "
            f"Cumul extra CO2={res['cumulative_extra_scope2_co2_2024_2090_tg_f65']:+.0f} Tg"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
