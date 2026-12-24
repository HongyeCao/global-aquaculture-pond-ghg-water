"""Automated Zenodo REST API deposition, streaming Bucket upload, MD5 audit, and release script.

Reads ``ZENODO_ACCESS_TOKEN`` exclusively from the environment (never stored on disk or logged).
Enforces Stage-2 SHA-256 lock verification before uploading and requires 100% MD5 checksum parity
plus a full passing ``pytest`` suite prior to publishing with ``--publish``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import netCDF4 as nc
import requests

from src.stage2_lock_master import validate_master_schema
from src.units_and_physics import compute_sha256

ZENODO_API_BASE = "https://zenodo.org/api/deposit/depositions"
ZENODO_SANDBOX_BASE = "https://sandbox.zenodo.org/api/deposit/depositions"

# Core reproducible archival assets (relative to repository root)
CORE_ARCHIVE_ASSETS: list[tuple[str, Path]] = [
    ("master_aquaculture_flux.csv", Path("data/processed/master_aquaculture_flux.csv")),
    ("master_aquaculture_flux.sha256", Path("data/processed/master_aquaculture_flux.sha256")),
    ("data_exclusion_log.csv", Path("data/processed/data_exclusion_log.csv")),
    (
        "supplementary_rice_aquaculture_coculture.csv",
        Path("data/processed/supplementary_rice_aquaculture_coculture.csv"),
    ),
    (
        "supplementary_offseason_drainage.csv",
        Path("data/processed/supplementary_offseason_drainage.csv"),
    ),
    ("ghcip_global_pond_mask_0p25deg.nc", Path("data/processed/ghcip_global_pond_mask_0p25deg.nc")),
    ("v2_flagship_gridded_outputs.nc", Path("output/v2_flagship_gridded_outputs.nc")),
    ("v2_flagship_diagnostics.json", Path("output/v2_flagship_diagnostics.json")),
    ("Source_Data.xlsx", Path("output/Source_Data.xlsx")),
    ("Supplementary_Software_v1.0.0.zip", Path("Supplementary_Software_v1.0.0.zip")),
]

SOFTWARE_ZIP_INCLUDE_ROOT_FILES = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    ".zenodo.json",
    ".gitignore",
    "Makefile",
    "environment.yml",
    "pyproject.toml",
)

SOFTWARE_ZIP_INCLUDE_DIRS = (
    "src",
    "tests",
    "config",
)

SOFTWARE_ZIP_INCLUDE_EXTRA_FILES = (
    "data/processed/master_aquaculture_flux.csv",
    "data/processed/master_aquaculture_flux.sha256",
    "data/processed/data_exclusion_log.csv",
    "data/processed/reference_registry.csv",
    "data/processed/master_temp_backfill_sensitivity.csv",
    "data/processed/supplementary_offseason_drainage.csv",
    "data/processed/supplementary_rice_aquaculture_coculture.csv",
    "manuscript/main.tex",
    "manuscript/si.tex",
    "manuscript/references.bib",
    "manuscript/results_macros.tex",
    "manuscript/reporting_summary_checklist.md",
)

EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".so", ".env"}


def compute_digest(path: Path, algo: str = "md5", chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def build_clean_software_zip(out_zip: Path, repo_root: Path = Path(".")) -> Path:
    """Create a clean, cache-free, secret-free software & test snapshot archive."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    added: list[str] = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in SOFTWARE_ZIP_INCLUDE_ROOT_FILES:
            fp = repo_root / rel
            if fp.is_file():
                zf.write(fp, arcname=rel)
                added.append(rel)

        for dname in SOFTWARE_ZIP_INCLUDE_DIRS:
            base = repo_root / dname
            if not base.is_dir():
                continue
            for fp in sorted(base.rglob("*")):
                if not fp.is_file():
                    continue
                if any(part in EXCLUDED_PARTS for part in fp.parts):
                    continue
                if fp.suffix in EXCLUDED_SUFFIXES or fp.name.startswith(".env"):
                    continue
                arc = fp.relative_to(repo_root).as_posix()
                zf.write(fp, arcname=arc)
                added.append(arc)

        for rel in SOFTWARE_ZIP_INCLUDE_EXTRA_FILES:
            fp = repo_root / rel
            if fp.is_file():
                zf.write(fp, arcname=rel)
                added.append(rel)

    print(
        f"[PACK] Built clean software archive: {out_zip} "
        f"({len(added)} files, {out_zip.stat().st_size / 1024:.1f} KiB)"
    )
    return out_zip


def ensure_netcdf_zlib(nc_path: Path, tmp_dir: Path, complevel: int = 5) -> Path:
    """Verify NetCDF multi-dimensional variables use zlib compression; recompress into tmp_dir if not."""
    needs_recompress = False
    with nc.Dataset(nc_path, "r") as ds:
        for vname, var in ds.variables.items():
            if var.ndim >= 2:
                flt = var.filters() or {}
                if not flt.get("zlib", False):
                    needs_recompress = True
                    break

    if not needs_recompress:
        print(
            f"[NETCDF] {nc_path.name} already zlib-compressed "
            f"({nc_path.stat().st_size / (1024 * 1024):.2f} MiB); using exact source file."
        )
        return nc_path

    out_nc = tmp_dir / nc_path.name
    with nc.Dataset(nc_path, "r") as src, nc.Dataset(out_nc, "w", format="NETCDF4") as dst:
        dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, None if dim.isunlimited() else len(dim))
        for vname, var in src.variables.items():
            fill_val = var._FillValue if "_FillValue" in var.ncattrs() else None
            use_zlib = var.ndim >= 2
            dst_var = dst.createVariable(
                vname,
                var.datatype,
                var.dimensions,
                zlib=use_zlib,
                complevel=complevel if use_zlib else 0,
                shuffle=use_zlib,
                fill_value=fill_val,
            )
            dst_var.setncatts({k: var.getncattr(k) for k in var.ncattrs() if k != "_FillValue"})
            dst_var[:] = var[:]

    print(
        f"[NETCDF] Recompressed {nc_path.name} with zlib (level={complevel}): "
        f"{nc_path.stat().st_size / (1024 * 1024):.2f} -> {out_nc.stat().st_size / (1024 * 1024):.2f} MiB"
    )
    return out_nc


def load_zenodo_metadata(meta_path: Path = Path(".zenodo.json")) -> dict:
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing Zenodo metadata file: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def run_full_pytest() -> None:
    print("[QA] Running full pytest suite prior to Zenodo release...")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError("Full pytest suite failed; aborting Zenodo publication.")
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"
    print(f"[QA] Pytest passed: {summary}")


def _request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    max_attempts: int = 5,
    **kwargs,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.request(method, url, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts:
                wait_s = min(30, 3 * attempt)
                print(
                    f"[RETRY] HTTP {resp.status_code} from {method} {url} "
                    f"(attempt {attempt}/{max_attempts}); sleeping {wait_s}s..."
                )
                time.sleep(wait_s)
                continue
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_attempts:
                wait_s = min(30, 3 * attempt)
                print(
                    f"[RETRY] Network error on {method} {url}: {exc} "
                    f"(attempt {attempt}/{max_attempts}); sleeping {wait_s}s..."
                )
                time.sleep(wait_s)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Exhausted retries for {method} {url}")


def upload_and_verify_zenodo(
    token: str,
    api_base: str,
    metadata: dict,
    assets: list[tuple[str, Path]],
    publish: bool,
    skip_pytest: bool,
    receipt_path: Path,
    deposition_id: int | None = None,
) -> dict:
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})

    # 1. Create or resume draft deposition
    if deposition_id is not None:
        print(f"[ZENODO] Resuming existing draft deposition ID={deposition_id}...")
        r_get = _request_with_retry(session, "GET", f"{api_base}/{deposition_id}", timeout=60)
        if r_get.status_code != 200:
            raise RuntimeError(
                f"Failed to fetch existing deposition {deposition_id} (HTTP {r_get.status_code}): {r_get.text[:500]}"
            )
        dep = r_get.json()
    else:
        print(f"[ZENODO] Creating new draft deposition at {api_base}...")
        r_create = _request_with_retry(session, "POST", api_base, json={}, timeout=60)
        if r_create.status_code not in (200, 201):
            raise RuntimeError(f"Failed to create Zenodo deposition (HTTP {r_create.status_code}): {r_create.text[:500]}")
        dep = r_create.json()

    dep_id = dep["id"]
    bucket_url = dep["links"]["bucket"]
    prereserved_doi = dep.get("metadata", {}).get("prereserve_doi", {}).get("doi", "")
    print(f"[ZENODO] Active draft deposition ID={dep_id} (pre-reserved DOI: {prereserved_doi})")

    # 2. Update deposition metadata from .zenodo.json
    meta_payload = dict(metadata)
    meta_payload["prereserve_doi"] = True
    r_meta = _request_with_retry(session, "PUT", f"{api_base}/{dep_id}", json={"metadata": meta_payload}, timeout=60)
    if r_meta.status_code != 200:
        raise RuntimeError(f"Failed to update deposition metadata (HTTP {r_meta.status_code}): {r_meta.text[:600]}")
    print(f"[ZENODO] Applied .zenodo.json metadata (title='{meta_payload.get('title', '')}')")

    existing_files = {
        f.get("filename", ""): f.get("checksum", "") for f in (r_meta.json().get("files") or [])
    }

    # 3. Stream upload every asset to Bucket URL and verify MD5 checksum 100%
    uploaded_files: list[dict] = []
    for remote_name, local_path in assets:
        if not local_path.is_file():
            raise FileNotFoundError(f"Required archive asset not found: {local_path}")
        local_md5 = compute_digest(local_path, "md5")
        local_sha256 = compute_digest(local_path, "sha256")
        size_bytes = local_path.stat().st_size

        existing_md5 = existing_files.get(remote_name, "")
        if existing_md5.lower() == local_md5.lower():
            print(f"[SKIP/VERIFIED] {remote_name}: already present on draft with matching MD5 ({local_md5})")
            uploaded_files.append(
                {
                    "filename": remote_name,
                    "size_bytes": size_bytes,
                    "md5": local_md5,
                    "remote_checksum": f"md5:{existing_md5}",
                    "sha256": local_sha256,
                }
            )
            continue

        print(f"[UPLOAD] Streaming {remote_name} ({size_bytes / 1024:.1f} KiB, MD5={local_md5})...")
        r_up: requests.Response | None = None
        for attempt in range(1, 6):
            try:
                with local_path.open("rb") as fh:
                    r_up = session.put(
                        f"{bucket_url}/{remote_name}",
                        data=fh,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=600,
                    )
                if r_up.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                    wait_s = min(30, 4 * attempt)
                    print(
                        f"[RETRY] Bucket PUT {remote_name} returned HTTP {r_up.status_code} "
                        f"(attempt {attempt}/5); sleeping {wait_s}s..."
                    )
                    time.sleep(wait_s)
                    continue
                break
            except requests.RequestException as exc:
                if attempt < 5:
                    wait_s = min(30, 4 * attempt)
                    print(
                        f"[RETRY] Bucket PUT {remote_name} network error: {exc} "
                        f"(attempt {attempt}/5); sleeping {wait_s}s..."
                    )
                    time.sleep(wait_s)
                    continue
                raise

        if r_up is None or r_up.status_code not in (200, 201):
            code = r_up.status_code if r_up is not None else "NONE"
            body = r_up.text[:500] if r_up is not None else ""
            raise RuntimeError(f"Bucket upload failed for {remote_name} (HTTP {code}): {body}")
        resp_json = r_up.json()
        remote_checksum = resp_json.get("checksum", "")
        remote_md5 = remote_checksum.split(":", 1)[1] if ":" in remote_checksum else remote_checksum

        if remote_md5.lower() != local_md5.lower():
            raise RuntimeError(
                f"MD5 mismatch for {remote_name}! local={local_md5} vs remote={remote_md5}. Aborting."
            )
        print(f"[VERIFIED] {remote_name}: MD5 100% match ({remote_md5})")
        uploaded_files.append(
            {
                "filename": remote_name,
                "size_bytes": size_bytes,
                "md5": local_md5,
                "remote_checksum": remote_checksum,
                "sha256": local_sha256,
            }
        )

    # 4. Publish if requested (only after 100% MD5 match + full pytest pass)
    published_doi = prereserved_doi
    concept_doi = dep.get("conceptdoi", "")
    record_url = dep.get("links", {}).get("html", "")
    state = "unsubmitted"

    if publish:
        if not skip_pytest:
            run_full_pytest()
        print(f"[ZENODO] Publishing deposition ID={dep_id} (version {metadata.get('version', '1.0.0')})...")
        r_pub = _request_with_retry(
            session, "POST", f"{api_base}/{dep_id}/actions/publish", max_attempts=4, timeout=180
        )
        if r_pub.status_code not in (200, 201, 202):
            raise RuntimeError(f"Zenodo publish failed (HTTP {r_pub.status_code}): {r_pub.text[:600]}")
        pub_json = r_pub.json()
        published_doi = pub_json.get("doi", published_doi)
        concept_doi = pub_json.get("conceptdoi", concept_doi)
        record_url = pub_json.get("links", {}).get("record_html", pub_json.get("links", {}).get("html", ""))
        state = "published"
        print(f"[PUBLISHED] Permanent Zenodo DOI minted: {published_doi}")
        print(f"[PUBLISHED] Record URL: {record_url}")
    else:
        print(f"[DRAFT READY] Draft ID={dep_id} uploaded & MD5-verified (pre-reserved DOI: {prereserved_doi}).")
        print("[DRAFT READY] Re-run with --publish to permanently mint the DOI.")

    receipt = {
        "deposition_id": dep_id,
        "state": state,
        "doi": published_doi,
        "doi_url": f"https://doi.org/{published_doi}" if published_doi else "",
        "concept_doi": concept_doi,
        "record_url": record_url,
        "version": metadata.get("version", "1.0.0"),
        "title": metadata.get("title", ""),
        "files": uploaded_files,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[RECEIPT] Saved sanitized deployment receipt to {receipt_path}")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package software snapshot and deploy reproducibility archive to Zenodo."
    )
    parser.add_argument("--publish", action="store_true", help="Publish deposition after MD5 and pytest verification.")
    parser.add_argument("--sandbox", action="store_true", help="Target Zenodo Sandbox API instead of production.")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip re-running pytest before --publish.")
    parser.add_argument(
        "--software-zip-only",
        action="store_true",
        help="Only build Supplementary_Software_v1.0.0.zip locally without calling Zenodo API.",
    )
    parser.add_argument(
        "--deposition-id",
        type=int,
        default=None,
        help="Resume uploading into an existing draft deposition ID instead of creating a new draft.",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path("output/zenodo_deployment_receipt.json"),
        help="Path to write sanitized JSON deployment receipt.",
    )
    args = parser.parse_args()

    # Guardrail 1: Verify Stage-2 SHA-256 hash lock before anything else
    csv_path = Path("data/processed/master_aquaculture_flux.csv")
    sha_path = Path("data/processed/master_aquaculture_flux.sha256")
    excl_path = Path("data/processed/data_exclusion_log.csv")
    validate_master_schema(csv_path, excl_path)
    recorded_hash = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_hash = compute_sha256(csv_path)
    if actual_hash != recorded_hash:
        raise RuntimeError(
            f"Stage-2 SHA-256 lock mismatch on {csv_path}: expected {recorded_hash}, got {actual_hash}"
        )
    print(f"[VERIFIED] Stage-2 SHA-256 lock intact ({actual_hash[:12]}...).")

    # Always ensure clean Supplementary_Software_v1.0.0.zip (and mirror Supplementary_Software.zip) exist
    sw_zip = build_clean_software_zip(Path("Supplementary_Software_v1.0.0.zip"))
    shutil.copyfile(sw_zip, Path("Supplementary_Software.zip"))

    if args.software_zip_only:
        print("[DONE] Built clean software archives locally.")
        return

    token = os.environ.get("ZENODO_ACCESS_TOKEN", "").strip()
    if not token:
        print(
            "[WARNING] Environment variable ZENODO_ACCESS_TOKEN is not set.\n"
            "Local software archive Supplementary_Software_v1.0.0.zip has been packaged successfully.\n"
            "To upload to Zenodo, set your personal access token (deposit:write + deposit:actions):\n"
            "  export ZENODO_ACCESS_TOKEN='your_token_here'\n"
            "  python -m src.deploy_zenodo_archive --publish",
            file=sys.stderr,
        )
        sys.exit(2)

    metadata = load_zenodo_metadata(Path(".zenodo.json"))
    api_base = ZENODO_SANDBOX_BASE if args.sandbox else ZENODO_API_BASE

    with tempfile.TemporaryDirectory(prefix="zenodo_stage_") as tmp_str:
        tmp_dir = Path(tmp_str)
        staged_assets: list[tuple[str, Path]] = []
        for remote_name, local_path in CORE_ARCHIVE_ASSETS:
            if remote_name == "ghcip_global_pond_mask_0p25deg.nc":
                staged_path = ensure_netcdf_zlib(local_path, tmp_dir)
                staged_assets.append((remote_name, staged_path))
            else:
                staged_assets.append((remote_name, local_path))

        upload_and_verify_zenodo(
            token=token,
            api_base=api_base,
            metadata=metadata,
            assets=staged_assets,
            publish=args.publish,
            skip_pytest=args.skip_pytest,
            receipt_path=args.receipt,
            deposition_id=args.deposition_id,
        )


if __name__ == "__main__":
    main()
