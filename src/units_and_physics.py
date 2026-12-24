"""Core stoichiometric unit conversions, spherical grid geometry, and hash locks."""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

# IUPAC standard atomic / molar weights (g mol-1)
MW_C = 12.011
MW_N = 14.0067
MW_N2 = 28.0134
MW_CH4 = 16.043
MW_CO2 = 44.0095
MW_N2O = 44.0128

# WGS84 authalic Earth radius (meters) -> surface area ~ 5.100656e14 m2
EARTH_AUTHALIC_RADIUS_M = 6_371_007.2

# Explicit unit conversion factors to target daily full-molecule mass flux:
# Target for CH4: mg CH4 m-2 d-1
# Target for CO2: mg CO2 m-2 d-1
# Target for N2O: mg N2O m-2 d-1
UNIT_TO_MG_M2_D = {
    "CH4": {
        "mg ch4 m-2 d-1": 1.0,
        "mg ch4 m-2 h-1": 24.0,
        "mg ch4-c m-2 d-1": MW_CH4 / MW_C,
        "mg ch4-c m-2 h-1": 24.0 * (MW_CH4 / MW_C),
        "g ch4 m-2 d-1": 1_000.0,
        "g ch4 m-2 yr-1": 1_000.0 / 365.25,
        "kg ch4 ha-1 yr-1": (1_000_000.0 / 10_000.0) / 365.25,
        "kg ch4-c ha-1 yr-1": ((1_000_000.0 / 10_000.0) / 365.25) * (MW_CH4 / MW_C),
        "umol ch4 m-2 s-1": (MW_CH4 * 1e-3) * 86_400.0,
        "umol ch4 m-2 h-1": (MW_CH4 * 1e-3) * 24.0,
        "mmol ch4 m-2 d-1": MW_CH4,
    },
    "CO2": {
        "mg co2 m-2 d-1": 1.0,
        "mg co2 m-2 h-1": 24.0,
        "mg co2-c m-2 d-1": MW_CO2 / MW_C,
        "mg co2-c m-2 h-1": 24.0 * (MW_CO2 / MW_C),
        "g co2 m-2 d-1": 1_000.0,
        "g co2 m-2 yr-1": 1_000.0 / 365.25,
        "umol co2 m-2 s-1": (MW_CO2 * 1e-3) * 86_400.0,
        "mmol co2 m-2 d-1": MW_CO2,
    },
    "N2O": {
        "mg n2o m-2 d-1": 1.0,
        "mg n2o m-2 h-1": 24.0,
        "ug n2o m-2 h-1": 24.0 * 1e-3,
        "ug n2o m-2 d-1": 1e-3,
        "ug n2o-n m-2 h-1": 24.0 * 1e-3 * (MW_N2O / MW_N2),
        "ug n2o-n m-2 d-1": 1e-3 * (MW_N2O / MW_N2),
        "mg n2o-n m-2 d-1": MW_N2O / MW_N2,
        "mg n2o-n m-2 h-1": 24.0 * (MW_N2O / MW_N2),
        "nmol n2o m-2 s-1": (MW_N2O * 1e-6) * 86_400.0,
    },
}


def normalize_unit_string(unit_str: str) -> str:
    """Normalize whitespace and superscript conventions in raw unit strings."""
    if not isinstance(unit_str, str):
        raise ValueError(f"Unit must be a string, received: {unit_str!r}")
    cleaned = (
        unit_str.strip()
        .lower()
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("−", "-")
        .replace("^", "")
        .replace("day-1", "d-1")
        .replace("hr-1", "h-1")
        .replace("year-1", "yr-1")
        .replace("/m2/d", " m-2 d-1")
        .replace("/m2/h", " m-2 h-1")
    )
    return " ".join(cleaned.split())


def convert_flux_to_mg_m2_d(value: float, unit_str: str, gas: str) -> float:
    """Convert raw flux value to standardized mg <GAS> m-2 d-1.

    Raises KeyError if unit_str is unrecognized so CLI agents cannot guess factors.
    """
    gas_key = gas.strip().upper()
    if gas_key not in UNIT_TO_MG_M2_D:
        raise ValueError(f"Unsupported gas species: {gas}")
    norm_unit = normalize_unit_string(unit_str)
    mapping = UNIT_TO_MG_M2_D[gas_key]
    if norm_unit not in mapping:
        raise KeyError(
            f"Unrecognized unit '{unit_str}' (normalized: '{norm_unit}') for {gas_key}. "
            "Flag this record for human Stage-2 verification."
        )
    return float(value) * mapping[norm_unit]


def compute_grid_area_m2(res_deg: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact spherical cell areas (m2) on a global lat-lon grid.

    Returns:
        lats: 1D array of cell center latitudes (-90 + res/2 ... 90 - res/2)
        lons: 1D array of cell center longitudes (-180 + res/2 ... 180 - res/2)
        area_2d: 2D array (n_lat, n_lon) of cell surface area in m2
    """
    if res_deg <= 0 or (180.0 / res_deg) % 1 != 0:
        raise ValueError(f"Invalid grid resolution: {res_deg}")
    n_lat = int(round(180.0 / res_deg))
    n_lon = int(round(360.0 / res_deg))

    lat_edges = np.linspace(-90.0, 90.0, n_lat + 1)
    lats = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lons = np.linspace(-180.0 + res_deg / 2.0, 180.0 - res_deg / 2.0, n_lon)

    phi1 = np.deg2rad(lat_edges[:-1])
    phi2 = np.deg2rad(lat_edges[1:])
    dlon = np.deg2rad(res_deg)

    band_area = (EARTH_AUTHALIC_RADIUS_M ** 2) * dlon * (np.sin(phi2) - np.sin(phi1))
    area_2d = np.repeat(band_area[:, np.newaxis], n_lon, axis=1)
    return lats, lons, area_2d


def scale_flux_with_temperature(
    flux_ref: np.ndarray | float,
    temp_c: np.ndarray | float,
    theta: np.ndarray | float,
    t_ref_c: float = 20.0,
) -> np.ndarray | float:
    """Empirical exponential temperature response: E(T) = E_20 * theta^(T - 20)."""
    return flux_ref * np.power(theta, np.asarray(temp_c) - t_ref_c)


def compute_sha256(filepath: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def deduct_natural_small_waterbody_overlap(
    natural_small_lake_frac: np.ndarray, aquaculture_pond_frac: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure aquaculture pond fraction + natural small-lake fraction do not double-count water."""
    adjusted_natural = np.maximum(0.0, natural_small_lake_frac - aquaculture_pond_frac)
    total_frac = adjusted_natural + aquaculture_pond_frac
    if np.any(total_frac > 1.0 + 1e-9):
        scale = np.where(total_frac > 1.0, 1.0 / total_frac, 1.0)
        adjusted_natural = adjusted_natural * scale
        aquaculture_pond_frac = aquaculture_pond_frac * scale
    return adjusted_natural, aquaculture_pond_frac
