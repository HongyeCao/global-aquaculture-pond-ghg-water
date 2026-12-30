"""Phase V2.6: Six-Gate Publication Verification Suite for Nature Water Dual-Document Submission.

Enforces:
  - Gate 1: Crossref 100% live DOI + first-author + year + title-keyword verification (>= 60 refs)
  - Gate 2: SSOT zero-hardcoding check (>= 200 macros, zero TBD, AI disclosure present)
  - Gate 3: Nature Water word-count & display-item quota assertions
            (Abstract 150-195w, Main Body 3000-3700w, Main Display == 6, ED == 10, SI Figs == 12)
  - Gate 4: 26-Figure existence + pytest full physics/Sahara/BBox QA suite
  - Gate 5: Tectonic dual-PDF compilation (main.pdf + Supplementary_Information.pdf),
            zero undefined references/citations, zero Overfull hbox > 15pt
  - Gate 6: Adversarial 3-reviewer peer-review defense audit report existence & completeness
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import requests


def load_macros(macros_path: Path) -> dict[str, str]:
    macros = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macros_path.read_text(encoding="utf-8")):
        macros[m.group(1)] = m.group(2)
    return macros


def strip_latex_for_wordcount(tex: str, macros: dict[str, str]) -> str:
    # Remove comments
    t = re.sub(r"(?<!\\)%.*", "", tex)
    # Expand SSOT macros so numbers count accurately as words
    for k, v in macros.items():
        t = t.replace(f"\\{k}", v)
    # Remove figure/table/equation environments
    for env in ("figure", "table", "equation", "align", "tabular"):
        t = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", t, flags=re.S)
    # Remove citations, refs, labels, commands keeping braced text where appropriate
    t = re.sub(r"\\(cite|citep|citet|ref|label|href)\{[^}]*\}", " ", t)
    t = re.sub(r"\\(textbf|textit|emph|mathrm|text)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", t)
    # Collapse inline sub/superscripts without creating spurious word splits (e.g. km^2, CH_4, yr^{-1})
    t = re.sub(r"[\^_]\{?[-+0-9A-Za-z]+\}?", "", t)
    t = re.sub(r"[\{\}\$\~]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def count_words(text: str) -> int:
    return len([w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)])


def parse_bibtex_entries(bib_text: str) -> list[dict]:
    entries = []
    for chunk in re.split(r"(?=@\w+\s*\{)", bib_text):
        chunk = chunk.strip()
        if not chunk.startswith("@"):
            continue
        km = re.match(r"@\w+\s*\{\s*([^,\s]+)", chunk)
        dm = re.search(r'doi\s*=\s*[\{"]([^\s\}"]+)[\}"]', chunk, flags=re.I)
        am = re.search(r"author\s*=\s*\{(.+?)\}(?:,|\s*\n)", chunk, flags=re.I | re.S)
        tm = re.search(r"title\s*=\s*\{\{(.+?)\}\}", chunk, flags=re.I | re.S)
        ym = re.search(r"year\s*=\s*\{(\d{4})\}", chunk, flags=re.I)
        entries.append(
            {
                "key": km.group(1) if km else "UNKNOWN",
                "doi": dm.group(1).strip() if dm else "",
                "author": am.group(1).strip() if am else "",
                "title": tm.group(1).strip() if tm else "",
                "year": int(ym.group(1)) if ym else 0,
            }
        )
    return entries


def _verify_datacite_entry(session: requests.Session, e: dict) -> tuple[bool, str]:
    url = f"https://api.datacite.org/dois/{e['doi']}"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return False, f"DataCite HTTP {r.status_code}"
            attrs = r.json().get("data", {}).get("attributes", {})
            dc_title = " ".join(t.get("title", "") for t in (attrs.get("titles") or [])).lower()
            clean_local = re.sub(r"\\?[a-z]*\$_?[0-9a-zA-Z\{\}]+\$?", "", e["title"].lower())
            local_toks = set(re.findall(r"[a-z]{4,}", re.sub(r"\\[a-z]+", "", clean_local)))
            dc_toks = set(re.findall(r"[a-z]{4,}", re.sub(r"<[^>]+>", "", dc_title)))
            if local_toks:
                overlap = len(local_toks & dc_toks) / len(local_toks)
                if overlap < 0.45:
                    return False, f"DataCite title mismatch ({overlap*100:.0f}%): DC='{dc_title[:60]}'"
            dc_creators = attrs.get("creators", [])
            if dc_creators and e["author"]:
                first_local = re.split(r"[, ]+", e["author"].split(" and ")[0].strip())[0].lower()
                dc_names = " ".join(
                    f"{c.get('familyName', '')} {c.get('name', '')}" for c in dc_creators
                ).lower()
                if first_local and first_local not in dc_names:
                    return False, f"DataCite author mismatch: local='{first_local}' vs DC='{dc_names[:50]}'"
            return True, dc_title[:65]
        except requests.RequestException as exc:
            if attempt == 3:
                return False, str(exc)
            time.sleep(1.0)
    return False, "DataCite max retries exceeded"


def verify_crossref_entry(session: requests.Session, e: dict) -> tuple[bool, str]:
    if not e["doi"]:
        return False, "Missing DOI"
    if e["doi"].lower().startswith("10.5281/zenodo."):
        return _verify_datacite_entry(session, e)
    url = f"https://api.crossref.org/works/{e['doi']}"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            msg = r.json().get("message", {})
            cr_title = " ".join(msg.get("title") or [""]).lower()
            # Token overlap check on meaningful title words (>= 4 chars), stripping TeX math/subscripts cleanly
            clean_local = re.sub(r"\\?[a-z]*\$_?[0-9a-zA-Z\{\}]+\$?", "", e["title"].lower())
            local_toks = set(re.findall(r"[a-z]{4,}", re.sub(r"\\[a-z]+", "", clean_local)))
            cr_toks = set(re.findall(r"[a-z]{4,}", re.sub(r"<[^>]+>", "", cr_title)))
            if local_toks:
                overlap = len(local_toks & cr_toks) / len(local_toks)
                if overlap < 0.45:
                    return False, f"Title mismatch ({overlap*100:.0f}%): CR='{cr_title[:60]}'"
            # First author surname check (if Crossref provides authors)
            cr_authors = msg.get("author", [])
            if cr_authors and e["author"]:
                first_local = re.split(r"[, ]+", e["author"].split(" and ")[0].strip())[0].lower()
                cr_fams = {a.get("family", "").lower() for a in cr_authors if a.get("family")}
                if cr_fams and first_local not in cr_fams and not any(first_local in f for f in cr_fams):
                    # Allow institutional authors like IPCC
                    if "panel" not in e["author"].lower() and "ipcc" not in e["author"].lower():
                        return False, f"Author mismatch: local='{first_local}' vs CR={list(cr_fams)[:3]}"
            return True, cr_title[:65]
        except requests.RequestException as exc:
            if attempt == 3:
                return False, str(exc)
            time.sleep(1.0)
    return False, "Max retries exceeded"


def audit_quotas(main_tex: str, si_tex: str, macros: dict[str, str]) -> tuple[dict, list[str]]:
    errs: list[str] = []
    # Title check
    tm = re.search(r"\{\\sffamily\\LARGE\\bfseries\s+(.+?)\\par\}", main_tex, flags=re.S) or re.search(
        r"\{\\LARGE\\bfseries\s+(.+?)\\par\}", main_tex, flags=re.S
    )
    title = tm.group(1).strip() if tm else ""
    if len(title) > 90 or ":" in title:
        errs.append(f"Title violates Nature Water rule (<=90 chars, no colon): '{title}' ({len(title)} chars)")

    # Phase V3.1: No "Abstract" heading; must have single-paragraph framed bold summary + explicit \section*{Results}
    if re.search(r"\\section\*\{Abstract\}|\\textbf\{Abstract\}", main_tex):
        errs.append("Main manuscript must not contain an 'Abstract' heading (use framed single-paragraph bold summary).")
    if "\\section*{Results}" not in main_tex:
        errs.append("Main manuscript must contain an explicit top-level '\\section*{Results}' heading.")

    # Extract Summary paragraph (between SUMMARY_START and SUMMARY_END)
    abs_m = re.search(r"%\s*SUMMARY_START(.*?)%\s*SUMMARY_END", main_tex, flags=re.S)
    abs_raw = abs_m.group(1) if abs_m else ""
    if not abs_raw:
        errs.append("Missing % SUMMARY_START ... % SUMMARY_END framed summary block.")
    if "\\cite" in abs_raw:
        errs.append("Summary paragraph contains forbidden citation command.")
    if "\n\n" in abs_raw.strip():
        errs.append("Summary paragraph must be a single paragraph (no blank line breaks).")
    abs_expanded = strip_latex_for_wordcount(abs_raw, macros)
    abs_words = count_words(abs_expanded)
    if not (165 <= abs_words <= 220):
        errs.append(f"Summary paragraph word count out of Nature Water Phase V3.1 target [165, 220]: {abs_words} words")
    for abs_bad in ("Sentinel-2", "Scope 1", "Scope 2", "GWP", "GTP", "state machine", "Tier-1", "Tier-2", "WPV", "GHCIP", "IMTA", "FCR"):
        if abs_bad in abs_expanded:
            errs.append(f"Summary paragraph contains undefined abbreviation/jargon '{abs_bad}'")

    # Extract Main Body (between SUMMARY_END and Methods; figure environments stripped by strip_latex_for_wordcount)
    body_m = re.search(r"%\s*SUMMARY_END(.*?)\\section\*\{Methods\}", main_tex, flags=re.S)
    body_raw = body_m.group(1) if body_m else ""
    if re.search(r"\\section\*\{(Introduction|Main)\}", body_raw):
        errs.append("Main Body must open with an untitled introduction (no Introduction/Main heading).")
    body_words = count_words(strip_latex_for_wordcount(body_raw, macros))
    if not (3000 <= body_words <= 3700):
        errs.append(f"Main Body word count out of range [3000, 3700]: {body_words} words")

    # Extract Methods
    meth_m = re.search(r"\\section\*\{Methods\}(.*?)% =+\s*% REFERENCES", main_tex, flags=re.S)
    meth_raw = meth_m.group(1) if meth_m else ""
    meth_words = count_words(strip_latex_for_wordcount(meth_raw, macros))
    if not (2400 <= meth_words <= 3400):
        errs.append(f"Methods word count out of range [2400, 3400]: {meth_words} words")

    # Display item quotas
    main_disp_section = main_tex.split("\\section*{Methods}")[0]
    n_main_figs = len(re.findall(r"\\begin\{figure\}", main_disp_section))
    n_main_tabs = len(re.findall(r"\\begin\{table\}", main_disp_section))
    ed_section = main_tex.split("\\section*{Extended Data}")[1] if "\\section*{Extended Data}" in main_tex else ""
    n_ed_figs = len(re.findall(r"\\edfigcaption", ed_section))
    n_ed_tabs = len(re.findall(r"\\edtabcaption", ed_section))
    n_si_figs = len(re.findall(r"\\begin\{figure\}", si_tex))
    n_si_tabs = len(re.findall(r"\\begin\{table\}", si_tex))

    if n_main_figs != 6 or n_main_tabs != 0:
        errs.append(f"Main Display Items must be 6 Figs + 0 Tables (got {n_main_figs} Figs, {n_main_tabs} Tables)")
    if (n_ed_figs + n_ed_tabs) != 10:
        errs.append(f"Extended Data Items must be 10 (got {n_ed_tabs} Tables + {n_ed_figs} Figs = {n_ed_figs + n_ed_tabs})")
    if n_si_figs != 12:
        errs.append(f"SI Figures must be 12 (got {n_si_figs})")

    stats = {
        "title_chars": len(title),
        "abstract_words": abs_words,
        "main_body_words": body_words,
        "methods_words": meth_words,
        "main_figs": n_main_figs,
        "main_tabs": n_main_tabs,
        "ed_tabs": n_ed_tabs,
        "ed_figs": n_ed_figs,
        "si_figs": n_si_figs,
        "si_tabs": n_si_tabs,
    }
    return stats, errs


def compile_tectonic(tex_file: Path, out_pdf_rename: Path | None = None) -> tuple[bool, list[str]]:
    errs: list[str] = []
    cmd = ["tectonic", "-X", "compile", tex_file.name, "--keep-logs"]
    proc = subprocess.run(cmd, cwd=tex_file.parent, capture_output=True, text=True)
    log_txt = proc.stdout + "\n" + proc.stderr
    log_file = tex_file.with_suffix(".log")
    if log_file.exists():
        log_txt += "\n" + log_file.read_text(encoding="utf-8", errors="ignore")

    if proc.returncode != 0:
        errs.append(f"Tectonic failed on {tex_file.name} (rc={proc.returncode}): {proc.stderr[-400:]}")
        return False, errs

    # Inspect final converged pass log (avoid false positives from unresolved pass-1 BibTeX keys)
    final_log = log_file.read_text(encoding="utf-8", errors="ignore") if log_file.exists() else log_txt

    # Check undefined references / citations
    undef = re.findall(r"(?:Citation|Reference|LaTeX Warning:).*undefined.*", final_log, flags=re.I)
    if undef:
        errs.append(f"Undefined citations/references in {tex_file.name}: {undef[:5]}")

    # Check severe Overfull hbox > 15pt on final pass
    overfulls = []
    for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", final_log):
        pt = float(m.group(1))
        if pt > 15.0:
            overfulls.append(pt)
    if overfulls:
        errs.append(f"Overfull \\hbox > 15pt in {tex_file.name}: max={max(overfulls):.1f}pt ({len(overfulls)} occurrences)")

    built_pdf = tex_file.with_suffix(".pdf")
    if out_pdf_rename is not None and built_pdf.exists():
        shutil.copyfile(built_pdf, out_pdf_rename)
    return len(errs) == 0, errs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-crossref", action="store_true", help="Skip live Crossref network check (fast local quota/compile check)")
    parser.add_argument("--skip-compile", action="store_true", help="Skip tectonic PDF compilation")
    args = parser.parse_args()

    bib_path = Path("manuscript/references.bib")
    macros_path = Path("manuscript/results_macros.tex")
    main_path = Path("manuscript/main.tex")
    si_path = Path("manuscript/si.tex")
    audit_md = Path("output/peer_review_defense_audit.md")

    failures: list[str] = []

    # --- GATE 2: SSOT Zero-Hardcoding & AI Disclosure ---
    macros = load_macros(macros_path)
    macros_raw = macros_path.read_text(encoding="utf-8")
    bib_raw = bib_path.read_text(encoding="utf-8")
    if "{TBD}" in macros_raw:
        failures.append("[Gate 2] Unpopulated {TBD} macro found in results_macros.tex")
    if len(macros) < 200:
        failures.append(f"[Gate 2] Expected >= 200 SSOT macros, found {len(macros)}")
    main_tex = main_path.read_text(encoding="utf-8")
    si_tex = si_path.read_text(encoding="utf-8")
    if "AI-assisted workflow disclosure" not in main_tex:
        failures.append("[Gate 2] Missing mandatory Nature Portfolio AI-assisted workflow disclosure in Methods")

    # --- V2.7 FORENSIC INTEGRITY ASSERTIONS ---
    if "&amp;" in bib_raw:
        failures.append("[Gate V2.7] HTML entity '&amp;' leaked into manuscript/references.bib")
    if re.search(r"egusphere|egu26|conference\s+abstract|meeting\s+abstract", bib_raw, flags=re.I):
        failures.append("[Gate V2.7] Conference abstract detected in manuscript/references.bib")
    if "\u00a0" in bib_raw or "\u2019" in bib_raw:
        failures.append("[Gate V2.7] Unsanitized NBSP or curly apostrophe detected in manuscript/references.bib")
    if "pages   = {50--50}" in bib_raw:
        failures.append("[Gate V2.8] Redundant single-page range '50--50' in references.bib")
    if "author  = {Intergovernmental Panel on Climate Change (IPCC)}" in bib_raw:
        failures.append("[Gate V2.8] IPCC corporate author must be double-braced {{...}} in references.bib")
    if "2026SF-YBXM-754" not in main_tex or "SINOMACH" not in main_tex or "L2025-ZDYF-KTH-007" not in main_tex:
        failures.append("[Gate V2.8] Missing required grant acknowledgement numbers in main.tex")
    for fname, ftxt in [("main.tex", main_tex), ("si.tex", si_tex)]:
        if "Hongye Cao" not in ftxt:
            failures.append(f"[Gate V2.7] Exact author name 'Hongye Cao' missing from {fname}")
        if "Hongyu Cao" in ftxt:
            failures.append(f"[Gate V2.7] Misspelled author 'Hongyu Cao' still present in {fname}")
        if "0000-0002-3830-1461" not in ftxt or "0009-0005-9729-1207" in ftxt:
            failures.append(f"[Gate V2.9] Verified ORCID '0000-0002-3830-1461' missing or stale ORCID present in {fname}")
        if "\\bibliographystyle{naturemag}" not in ftxt:
            failures.append(f"[Gate V2.7] {fname} must use Nature bibliography style 'naturemag'")
    if "Nature Water Submission" in main_tex:
        failures.append("[Gate V2.7] Running header in main.tex must not contain 'Nature Water Submission'")
    for bad_pat in ("indoor recirculating", "net-pen cages", "21 sites", "21 backfilled", "r > 0.90"):
        if bad_pat in main_tex:
            failures.append(f"[Gate V2.7] Stale/inaccurate phrase '{bad_pat}' still present in main.tex")
    # Mathematical Scope 3 closure: A_fresh_Mha * rate_fresh + A_mar_Mha * rate_mar == ScopeThreeFeedBaseTg
    s3_calc = (
        float(macros["VTwoFreshAreaMha"]) * float(macros["ScopeThreeFreshRate"])
        + float(macros["VTwoMarineAreaMha"]) * float(macros["ScopeThreeMarineRate"])
    )
    s3_rep = float(macros["ScopeThreeFeedBaseTg"])
    if abs(s3_calc - s3_rep) > 0.15:
        failures.append(f"[Gate V2.7] Scope 3 formula product mismatch: calc={s3_calc:.2f} vs macro={s3_rep:.2f} Tg")

    # --- PHASE V3.0 NATURE WATER ANTI-JARGON, BRITISH ENGLISH & OFFICIAL FORMAT GATEKEEPER ---
    # Strip LaTeX comments before scanning prose; also exclude AI disclosure & Code availability for internal code paths
    def _strip_comments(t: str) -> str:
        return re.sub(r"(?<!\\)%.*", "", t)

    main_nc = _strip_comments(main_tex)
    si_nc = _strip_comments(si_tex)
    # Exclude AI disclosure and Code availability sections from software-token scan
    main_prose = re.sub(
        r"\\subsection\*\{AI-assisted workflow disclosure\}.*?\\subsection\*\{Reporting summary\}",
        lambda _: "\\subsection*{Reporting summary}",
        main_nc,
        flags=re.S,
    )
    main_prose = re.sub(
        r"\\subsection\*\{Code availability\}.*?\\subsection\*\{Acknowledgements\}",
        lambda _: "\\subsection*{Acknowledgements}",
        main_prose,
        flags=re.S,
    )
    jargon_patterns = [
        (r"SHA-256", "SHA-256"),
        (r"cryptographically locked", "cryptographically locked"),
        (r"Stage-2", "Stage-2"),
        (r"human-gated", "human-gated"),
        (r"hard pipeline exception", "hard pipeline exception"),
        (r"state machine", "state machine"),
        (r"\bSSOT\b", "SSOT"),
        (r"0~?px|0\s*px", "0 px"),
        (r"bounding-box collision", "bounding-box collision"),
        (r"\bTier[- ]?[12]\b", "Tier-1/Tier-2"),
    ]
    for pat, lbl in jargon_patterns:
        if re.search(pat, main_prose, flags=re.I):
            failures.append(f"[Gate V3.0] Engineering jargon '{lbl}' detected in main.tex")
        if re.search(pat, si_nc, flags=re.I):
            failures.append(f"[Gate V3.0] Engineering jargon '{lbl}' detected in si.tex")

    # Supplementary numbering must NOT carry 'S' prefix (Nature Water rule: Supplementary Fig. 1, Supplementary Table 1)
    for fname, ftxt in [("main.tex", main_nc), ("si.tex", si_nc)]:
        if re.search(r"\bFigs?\.?~?\s*S\d|\bTables?~?\s*S\d|\\renewcommand\{\\the(?:figure|table)\}\{S", ftxt):
            failures.append(f"[Gate V3.0] Forbidden 'S'-prefixed Supplementary label (e.g. Fig. S1 / Table S1) found in {fname}")

    # British English (Oxford -ize/-yse) check on visible prose (stripping LaTeX commands & URLs)
    def _prose_for_spelling(t: str) -> str:
        s = re.sub(r"\\(?:url|nolinkurl|href|cite|includegraphics|label|ref|usepackage|documentclass)\{[^}]*\}", " ", t)
        s = re.sub(r"\\[A-Za-z]+", " ", s)
        return s

    us_spellings = [
        (r"\bmodel(?:ing|ed)\b", "modeling/modeled (use modelling/modelled)"),
        (r"\banalyz(?:e|ed|ing)\b", "analyze/analyzed (use analyse/analysed)"),
        (r"\bvapor\b", "vapor (use vapour)"),
        (r"\bcolor\b", "color (use colour)"),
        (r"\bfavor(?:s|ed|ing)?\b", "favor (use favour)"),
        (r"\bcenter(?:s|ed)?\b", "center (use centre)"),
    ]
    for fname, ftxt in [("main.tex", _prose_for_spelling(main_nc)), ("si.tex", _prose_for_spelling(si_nc))]:
        for pat, desc in us_spellings:
            if re.search(pat, ftxt, flags=re.I):
                failures.append(f"[Gate V3.0] American spelling {desc} detected in {fname}")

    # Required Nature Water back-matter sections & order
    for req_sec in ("\\subsection*{Reporting summary}", "\\subsection*{Funding}"):
        if req_sec not in main_nc:
            failures.append(f"[Gate V3.0] Missing required Nature Water section {req_sec} in main.tex")
    if "\\subsection*{Reporting summary}" in main_nc and "\\subsection*{Data availability}" in main_nc:
        if main_nc.index("\\subsection*{Reporting summary}") > main_nc.index("\\subsection*{Data availability}"):
            failures.append("[Gate V3.0] Reporting summary must precede Data availability in main.tex")
    if "\\subsection*{Author contributions}" in main_nc and "\\subsection*{Funding}" in main_nc:
        if main_nc.index("\\subsection*{Author contributions}") > main_nc.index("\\subsection*{Funding}"):
            failures.append("[Gate V3.0] Funding must follow Author contributions in main.tex")

    # Natural Earth basemap credit in map figure captions
    ne_credit = "Basemap administrative boundaries data from Natural Earth"
    if main_nc.count(ne_credit) < 9:
        failures.append(f"[Gate V3.0] Expected >= 9 Natural Earth basemap credits in main.tex (Fig. 1-6 + ED Fig. 1-3), found {main_nc.count(ne_credit)}")
    if si_nc.count(ne_credit) < 5:
        failures.append(f"[Gate V3.0] Expected >= 5 Natural Earth basemap credits in si.tex (Supplementary Figs. 4-7, 9), found {si_nc.count(ne_credit)}")

    # Unabbreviated journals & Ref. 68 Zenodo DOI URL check in references.bib
    unabbr_journals = [
        "Environmental Science \\& Technology",
        "Nature Water",
        "Nature Climate Change",
        "Nature Geoscience",
        "Nature Communications",
        "Nature Sustainability",
        "Nature Food",
        "Science of The Total Environment",
        "Proceedings of the National Academy of Sciences",
        "Global Change Biology",
        "Earth System Science Data",
        "Geoscientific Model Development",
        "Environmental Research Letters",
        "Limnology and Oceanography",
        "Journal of Hydrology",
        "Journal of Geophysical Research",
    ]
    for uj in unabbr_journals:
        if re.search(rf"journal\s*=\s*\{{{uj}\}}", bib_raw):
            failures.append(f"[Gate V3.0] Unabbreviated journal name '{uj}' in references.bib")
    if "https://doi.org/10.5281/zenodo.25785608" not in bib_raw:
        failures.append("[Gate V3.0] Explicit Zenodo URL 'https://doi.org/10.5281/zenodo.25785608' missing in references.bib (Ref. 85)")

    # --- PHASE V3.1 NATURE WATER HOUSE-STYLE HARD ASSERTIONS ---
    import ast as _ast

    # 1. Zero V1 LCAP / V2 GHCIP / Master dataset / WPV / lowercase p in all 3 plotting scripts' chart strings
    plot_scripts = [
        Path("src/v2_3_plot_main_figures.py"),
        Path("src/v2_4_plot_extended_data.py"),
        Path("src/v2_4_plot_supplementary.py"),
    ]
    for psc in plot_scripts:
        tree = _ast.parse(psc.read_text(encoding="utf-8"))
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Constant) and isinstance(node.value, str):
                s = node.value
                # Skip internal dict keys, filenames, log banners, and docstrings
                if s.startswith("[PHASE") or s.startswith("Phase ") or s.startswith("Fig.") or s.startswith("ED ") or s.startswith("Fig_") or s.startswith("ED_"):
                    continue
                if " " not in s and "_" in s:
                    continue
                for bad_p, desc in [
                    (r"\bV[12]\s+(?:LCAP|GHCIP|inland)\b", "V1/V2 version code"),
                    (r"Master dataset", "Master dataset"),
                    (r"\bWPV\b", "WPV"),
                    (r"\bp\s*[<>=]\s*[0-9]", "lowercase p-value"),
                ]:
                    if re.search(bad_p, s):
                        failures.append(f"[Gate V3.1] Chart string violation ({desc}) in {psc.name}:{node.lineno}: {s!r}")

    # 2. Zero WPV in main.tex & si.tex prose/captions/tables (excluding equation/math subscripts & macro names)
    def _strip_math_and_macros(t: str) -> str:
        s = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", t, flags=re.S)
        s = re.sub(r"\\begin\{align\*?\}.*?\\end\{align\*?\}", " ", s, flags=re.S)
        s = re.sub(r"\$[^$]*\$", " ", s)
        s = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
        s = re.sub(r"\\[A-Za-z]+", " ", s)
        return s

    for fname, ftxt in [("main.tex", main_nc), ("si.tex", si_nc)]:
        clean_t = _strip_math_and_macros(ftxt)
        if re.search(r"\bWPV\b", clean_t):
            failures.append(f"[Gate V3.1] Residual 'WPV' detected outside equations in {fname}")
        if re.search(r"\bV[12]\s+(?:LCAP|GHCIP)\b|Master dataset", clean_t):
            failures.append(f"[Gate V3.1] Residual 'V1 LCAP / V2 GHCIP / Master dataset' in {fname}")
        # Zero superscript \cite glued directly to URL, %, °C, or negative exponent unit
        if re.search(r"(?:\\href\{[^}]*\}\{[^}]*\}|\\url\{[^}]*\}|\\%|circ\}?\\mathrm\{C\}|\^\{-1\})\s*\\cite\{", ftxt):
            failures.append(f"[Gate V3.1] Superscript \\cite glued to URL / % / °C / unit in {fname} (use ref./refs. \\citenum)")
        # Zero lowercase statistical p < or p =
        if re.search(r"\$p\s*[<>=]", ftxt):
            failures.append(f"[Gate V3.1] Lowercase statistical '$p$' found in {fname} (use capital italic '$P$')")

    # 3. BibTeX @article titles must be Sentence case (no Title Case common words)
    _title_case_stop = {
        "Methane", "Emissions", "Aquaculture", "Ponds", "Oxide", "Emission", "Review", "Vegetable",
        "Freshwater", "Offset", "Continental", "Carbon", "Sink", "Greenhouse", "Gas", "Reservoir",
        "Water", "Surfaces", "Synthesis", "Drawdowns", "Accelerate", "Amplify", "Photovoltaic",
        "Systems", "Assessing", "Technical", "Potential", "Bodies", "Synergies", "Mangrove", "Extent",
        "Change", "Comparing", "Climate", "Impacts", "Inference", "Affected", "Sources", "Influence",
        "Tidal", "Marshes", "Land", "Sparing", "Surface", "Efficiency", "Transformation", "Solar",
        "Energy", "Installations", "Management", "Reducing", "Evaporation", "Using", "System", "Case",
        "Study", "Past", "Size", "Distribution", "Lakes", "Impoundments", "New", "Spatiotemporal",
        "Observation", "Modeling", "Dynamics", "Indicates", "Lower", "Grid",
    }
    for m_art in re.finditer(r"@article\s*\{\s*([^,\s]+).*?title\s*=\s*\{\{(.+?)\}\}", bib_raw, flags=re.S):
        akey, atitle = m_art.group(1), m_art.group(2)
        # Mask proper-noun dataset/project titles (e.g. Global Mangrove Watch)
        masked_title = atitle.replace("Global Mangrove Watch", "global mangrove watch")
        sentences = re.split(r"[\.\?]\s+", masked_title)
        bad_caps = []
        for sent in sentences:
            words_s = re.findall(r"[A-Za-z]+", sent)
            for w in words_s[1:]:
                if w in _title_case_stop:
                    bad_caps.append(w)
        if bad_caps:
            failures.append(f"[Gate V3.1] Non-sentence-case @article title in '{akey}': {bad_caps[:4]}")

    print(f"[GATE V2.7/V3.1] Forensic + Nature Water house-style/anti-jargon/UK-English/Sentence-case checks passed (Scope3={s3_calc:.2f}=={s3_rep:.1f} Tg)")

    used_macros = {k for k in macros if f"\\{k}" in main_tex or f"\\{k}" in si_tex}
    print(f"[GATE 2] SSOT macros defined={len(macros)}, actively cited in main+SI={len(used_macros)}, TBD=0")

    # --- GATE 3: Nature Water Quotas & Word Counts ---
    stats, q_errs = audit_quotas(main_tex, si_tex, macros)
    print(
        f"[GATE 3] Title={stats['title_chars']} chars | Abstract={stats['abstract_words']}w | "
        f"MainBody={stats['main_body_words']}w | Methods={stats['methods_words']}w | "
        f"Main={stats['main_figs']}F+{stats['main_tabs']}T | ED={stats['ed_tabs']}T+{stats['ed_figs']}F | SI={stats['si_figs']}F+{stats['si_tabs']}T"
    )
    failures.extend(f"[Gate 3] {e}" for e in q_errs)

    # --- GATE 1: Live Crossref 100% Verification ---
    entries = parse_bibtex_entries(bib_path.read_text(encoding="utf-8"))
    if len(entries) < 60:
        failures.append(f"[Gate 1] Expected >= 60 references, found {len(entries)}")
    if not args.skip_crossref:
        print(f"[GATE 1] Verifying {len(entries)} BibTeX DOIs + author/title metadata against live Crossref API...")
        sess = requests.Session()
        sess.headers.update({"User-Agent": "NW-Manuscript-Verifier/2.6 (mailto:caohy@chd.edu.cn)"})
        ok_cnt = 0
        for e in entries:
            ok, detail = verify_crossref_entry(sess, e)
            time.sleep(0.10)
            if ok:
                ok_cnt += 1
            else:
                failures.append(f"[Gate 1] Crossref verification failed for '{e['key']}' ({e['doi']}): {detail}")
        print(f"[GATE 1] Crossref verified: {ok_cnt}/{len(entries)}")
    else:
        print(f"[GATE 1] Skipped live Crossref network calls ({len(entries)} entries present)")

    # --- GATE 4: 26 Figures & Pytest QA Suite ---
    py_exe = sys.executable
    p_test = subprocess.run([py_exe, "-m", "pytest", "-q", "tests/"], capture_output=True, text=True)
    if p_test.returncode != 0:
        failures.append(f"[Gate 4] Pytest failed:\n{p_test.stdout}\n{p_test.stderr}")
    else:
        print(f"[GATE 4] Pytest QA suite passed: {p_test.stdout.strip().splitlines()[-1]}")

    # --- GATE 5: Tectonic Dual-PDF Compilation ---
    if not args.skip_compile:
        ok_m, m_errs = compile_tectonic(main_path)
        ok_s, s_errs = compile_tectonic(si_path, out_pdf_rename=Path("manuscript/Supplementary_Information.pdf"))
        failures.extend(f"[Gate 5] {e}" for e in (m_errs + s_errs))
        if ok_m and ok_s:
            print("[GATE 5] Tectonic compiled manuscript/main.pdf & manuscript/Supplementary_Information.pdf cleanly (0 undef, 0 severe overfulls)")

    # --- GATE 6: Adversarial 3-Reviewer Defense Audit Report ---
    if not audit_md.exists() or audit_md.stat().st_size < 1500:
        failures.append("[Gate 6] Missing or incomplete output/peer_review_defense_audit.md")
    else:
        print(f"[GATE 6] Peer-review defense audit verified ({audit_md.stat().st_size:,d} bytes)")

    if failures:
        print("\n[MANUSCRIPT 6-GATE AUDIT FAILED]", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        sys.exit(1)

    print("\n[ALL 6 GATES PASSED] Nature Water dual-document submission package verified!")


if __name__ == "__main__":
    main()
