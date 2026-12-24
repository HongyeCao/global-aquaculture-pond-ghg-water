"""Stage 2 Gatekeeper: Lock or verify SHA-256 checksum of audited master flux CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd
import yaml

from src.units_and_physics import compute_sha256

REQUIRED_COLUMNS = {
    "record_id",
    "source_doi",
    "latitude",
    "longitude",
    "ecoclimatic_zone",
    "water_salinity_class",
    "species_group",
    "aeration_status",
    "feeding_regime",
    "gas_species",
    "flux_mg_m2_d",
    "water_temp_c",
}


def validate_master_schema(csv_path: Path, exclusion_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Audited master file missing: {csv_path}")
    if not exclusion_path.exists():
        raise FileNotFoundError(
            f"Nature Reporting Summary requires an explicit exclusion log: {exclusion_path}"
        )

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"master_aquaculture_flux.csv missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("master_aquaculture_flux.csv contains 0 rows.")
    if df["latitude"].isna().any() or df["longitude"].isna().any():
        raise ValueError("master_aquaculture_flux.csv contains NaN coordinates.")
    if not ((df["latitude"].between(-90, 90)) & (df["longitude"].between(-180, 180))).all():
        raise ValueError("Coordinates out of [-90, 90] / [-180, 180] bounds.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock or verify Stage-2 audited flux table.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true", help="Validate schema and write SHA-256 lockfile.")
    group.add_argument("--verify", action="store_true", help="Verify CSV matches locked SHA-256.")
    args = parser.parse_args()

    with open("config/project_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_path = Path(cfg["paths"]["master_flux_csv"])
    sha_path = Path(cfg["paths"]["master_flux_sha256"])
    excl_path = Path(cfg["paths"]["exclusion_log_csv"])

    validate_master_schema(csv_path, excl_path)
    current_hash = compute_sha256(csv_path)

    if args.lock:
        sha_path.write_text(f"{current_hash}  {csv_path.name}\n", encoding="utf-8")
        print(f"[LOCKED] {csv_path} -> SHA-256: {current_hash}")
    elif args.verify:
        if not sha_path.exists():
            print("[ABORT] Lockfile missing. Run Stage 2 human audit and `--lock` first.", file=sys.stderr)
            sys.exit(1)
        recorded_hash = sha_path.read_text(encoding="utf-8").strip().split()[0]
        if current_hash != recorded_hash:
            print(
                f"[ABORT] SHA-256 mismatch on {csv_path}! Expected {recorded_hash}, got {current_hash}.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"[VERIFIED] Stage-2 lock intact ({current_hash[:12]}...). Ready for Stage 3.")


if __name__ == "__main__":
    main()
