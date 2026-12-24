"""Stage 1: Fetch public Zenodo/Figshare datasets and build diagnostic tables for audit."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "NW-Aquaculture-GHG-Pipeline/1.2"})
    return session


def load_config(path: str = "config/project_config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_zenodo_metadata(session: requests.Session, record_id: str, out_dir: Path) -> dict:
    meta_file = out_dir / f"zenodo_{record_id}_metadata.json"
    if meta_file.exists() and meta_file.stat().st_size > 0:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    url = f"https://zenodo.org/api/records/{record_id}"
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    meta = resp.json()
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def fetch_figshare_metadata(session: requests.Session, article_id: str, out_dir: Path) -> dict:
    meta_file = out_dir / f"figshare_{article_id}_metadata.json"
    if meta_file.exists() and meta_file.stat().st_size > 0:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    url = f"https://api.figshare.com/v2/articles/{article_id}"
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    meta = resp.json()
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    max_mb: int = 500,
    auto_unzip_tabular: bool = True,
) -> bool:
    """Stream download file if smaller than max_mb."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Already downloaded: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        if auto_unzip_tabular and dest.suffix.lower() == ".zip":
            extract_tabular_from_zip(dest, dest.parent)
        return True
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        cl = int(r.headers.get("Content-Length", 0))
        if cl > max_mb * 1024 * 1024:
            print(f"[INFO] Deferred large archive ({cl / 1e6:.1f} MB): {dest.name}")
            return False
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"[OK] Downloaded: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    if auto_unzip_tabular and dest.suffix.lower() == ".zip":
        extract_tabular_from_zip(dest, dest.parent)
    return True


def extract_tabular_from_zip(zip_path: Path, raw_dir: Path) -> None:
    """Extract .csv/.xlsx/.xls/.m files nested inside downloaded .zip archives."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                inner_name = Path(member.filename).name
                if inner_name.startswith(".") or inner_name.startswith("__"):
                    continue
                if inner_name.lower().endswith((".csv", ".xlsx", ".xls", ".m")):
                    out_target = raw_dir / f"{zip_path.stem}__{inner_name}"
                    if not out_target.exists():
                        with zf.open(member) as src, open(out_target, "wb") as dst:
                            dst.write(src.read())
                        print(f"  [UNZIP] Extracted {out_target.name}")
    except zipfile.BadZipFile:
        print(f"[WARN] {zip_path.name} is not a valid zip archive.")


def is_aquaculture_flux_table(fpath: Path, bastviken_id: str, lcap_id: str) -> bool:
    """Exclude natural-lake gridded baseline matrices (17193077) and shapefile tables (5643036)."""
    name = fpath.name
    if name.startswith(f"{bastviken_id}_") or name.startswith(f"{lcap_id}_"):
        return False
    return True


def build_diagnostic_report(
    raw_dir: Path,
    compiled_xlsx: Path,
    diag_csv: Path,
    bastviken_id: str = "17193077",
    lcap_id: str = "5643036",
) -> None:
    """Compile ONLY aquaculture flux tables (excluding wide gridded natural-lake matrices)."""
    compiled_xlsx.parent.mkdir(parents=True, exist_ok=True)
    diag_csv.parent.mkdir(parents=True, exist_ok=True)

    all_tabular = sorted(
        list(raw_dir.glob("*.csv"))
        + list(raw_dir.glob("*.xlsx"))
        + list(raw_dir.glob("*.xls"))
    )
    flux_files = [f for f in all_tabular if is_aquaculture_flux_table(f, bastviken_id, lcap_id)]

    print(f"[SCAN] Found {len(all_tabular)} total tabular files in {raw_dir}; "
          f"selected {len(flux_files)} aquaculture flux table(s) for Stage-2 compilation.")

    if not flux_files:
        print("[WARN] No aquaculture tabular flux files found yet. Writing empty template.")
        pd.DataFrame(columns=["record_id", "source_doi", "gas_species", "raw_flux_value", "raw_flux_unit"]).to_excel(
            compiled_xlsx, index=False
        )
        pd.DataFrame(columns=["source_file", "sheet_name", "n_rows", "n_cols", "columns_preview"]).to_csv(
            diag_csv, index=False
        )
        return

    sheets_to_write: dict[str, pd.DataFrame] = {}
    diagnostics: list[dict] = []

    for fpath in flux_files:
        try:
            if fpath.suffix.lower() == ".csv":
                df = pd.read_csv(fpath)
                if len(df.columns) > 200:
                    print(f"[SKIP WIDE MATRIX] {fpath.name} has {len(df.columns)} columns (gridded matrix).")
                    continue
                meta_df = pd.DataFrame(
                    {"_source_filename": fpath.name, "_sheet_name": "csv"},
                    index=df.index,
                )
                clean_df = pd.concat([df.copy(), meta_df], axis=1)
                key = fpath.stem[:31]
                sheets_to_write[key] = clean_df
                diagnostics.append(
                    {
                        "source_file": fpath.name,
                        "sheet_name": "csv",
                        "n_rows": len(df),
                        "n_cols": len(df.columns),
                        "columns_preview": " | ".join(map(str, list(df.columns)[:20])),
                    }
                )
            else:
                # Pandas 4 compatible: read all sheets as dict via pd.read_excel(..., sheet_name=None)
                sheet_dict = pd.read_excel(fpath, sheet_name=None)
                for idx_s, (sname, sdf) in enumerate(sheet_dict.items(), start=1):
                    if sdf.empty:
                        continue
                    if len(sdf.columns) > 200:
                        print(
                            f"[SKIP WIDE MATRIX] {fpath.name} [{sname}] has {len(sdf.columns)} columns."
                        )
                        continue
                    meta_df = pd.DataFrame(
                        {"_source_filename": fpath.name, "_sheet_name": str(sname)},
                        index=sdf.index,
                    )
                    clean_df = pd.concat([sdf.copy(), meta_df], axis=1)
                    tab_title = f"S{idx_s}_{str(sname)}"[:31]
                    sheets_to_write[tab_title] = clean_df
                    diagnostics.append(
                        {
                            "source_file": fpath.name,
                            "sheet_name": str(sname),
                            "n_rows": len(sdf),
                            "n_cols": len(sdf.columns),
                            "columns_preview": " | ".join(map(str, list(sdf.columns)[:20])),
                        }
                    )
        except Exception as exc:
            print(f"[WARN] Could not parse {fpath.name}: {exc}")

    with pd.ExcelWriter(compiled_xlsx, engine="openpyxl") as writer:
        if sheets_to_write:
            for tab_name, frame in sheets_to_write.items():
                frame.to_excel(writer, sheet_name=tab_name, index=False)
        else:
            pd.DataFrame({"status": ["No non-matrix sheets found"]}).to_excel(
                writer, sheet_name="Summary", index=False
            )

    pd.DataFrame(diagnostics).to_csv(diag_csv, index=False, encoding="utf-8-sig")
    total_rows = sum(d["n_rows"] for d in diagnostics)
    print(
        f"[STAGE 1 COMPLETE] Wrote {compiled_xlsx} ({len(sheets_to_write)} sheet(s), "
        f"{total_rows} total rows) and {diag_csv}."
    )


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = build_http_session()

    bastviken_id = str(cfg["data_sources"]["bastviken_2025_zenodo_id"])
    lcap_id = str(cfg["data_sources"]["lcap_aquaculture_zenodo_id"])

    # Do not auto-unzip wide MATLAB/Excel baseline matrices during Stage 1 tabular scan;
    # keep archive intact in data/raw for Stage 3 baseline verification.
    for label, zid, unzip_flag in [
        ("Bastviken_2025_Baseline", bastviken_id, False),
        ("LCAP_Global_Aquaculture", lcap_id, False),
    ]:
        print(f"[FETCH] Zenodo {label} ({zid})...")
        try:
            meta = fetch_zenodo_metadata(session, zid, raw_dir)
            for fobj in meta.get("files", []):
                fname = fobj.get("key", f"zenodo_{zid}.bin")
                link = fobj.get("links", {}).get("self")
                if link and fname.lower().endswith((".csv", ".xlsx", ".xls", ".m", ".txt", ".md", ".zip")):
                    download_file(
                        session,
                        link,
                        raw_dir / f"{zid}_{fname}",
                        max_mb=250,
                        auto_unzip_tabular=unzip_flag,
                    )
        except requests.RequestException as exc:
            print(f"[WARN] Zenodo {zid} fetch issue: {exc}")

    fid = str(cfg["data_sources"]["aquaculture_flux_figshare_id"])
    print(f"[FETCH] Figshare Aquaculture Flux Compilation ({fid})...")
    try:
        fmeta = fetch_figshare_metadata(session, fid, raw_dir)
        for fobj in fmeta.get("files", []):
            fname = fobj.get("name", f"figshare_{fid}.dat")
            durl = fobj.get("download_url")
            if durl:
                download_file(
                    session,
                    durl,
                    raw_dir / f"figshare_{fid}_{fname}",
                    max_mb=250,
                    auto_unzip_tabular=True,
                )
    except requests.RequestException as exc:
        print(f"[WARN] Figshare article {fid} returned {exc}; check versioned DOI in browser if restricted.")

    build_diagnostic_report(
        raw_dir=raw_dir,
        compiled_xlsx=Path(cfg["paths"]["interim_compiled_xlsx"]),
        diag_csv=Path(cfg["paths"]["unit_diagnostic_csv"]),
        bastviken_id=bastviken_id,
        lcap_id=lcap_id,
    )
    print("[HUMAN GATE] Stop here. Upload data/interim/raw_aquaculture_compiled.xlsx for Stage 2 audit.")


if __name__ == "__main__":
    main()
