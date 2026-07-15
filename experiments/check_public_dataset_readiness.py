"""
Public dataset readiness check (Phase 5A, Part B).

Inspects data/external/ against the source registry. For each known source:
  1. Checks whether expected files exist.
  2. Attempts to load each found file.
  3. Infers schema (text/label/id columns).
  4. Normalizes a small preview of records.
  5. Saves machine-readable reports.

Works entirely offline — does not download anything.

Usage:
    python experiments/check_public_dataset_readiness.py
    python experiments/check_public_dataset_readiness.py --external-dir data/external/
    python experiments/check_public_dataset_readiness.py --include-network-refs
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import pandas as pd

from experiments.dataset_sources.source_registry import (
    REGISTRY,
    get_source,
    get_all_sources,
    get_expected_files_for_source,
)
from experiments.dataset_sources.public_llm_attack_loader import load_source_detailed
from experiments.dataset_sources.dataset_normalizer import (
    normalize_source,
    build_schema_report_row,
    infer_schema,
)

EXTERNAL_DIR = _ROOT / "data" / "external"
OUTPUT_DIR   = _ROOT / "results" / "public_sources"

# Sources that are external references — shown but not loaded/normalized
_NETWORK_REF_TYPES = {"external_network_reference", "encrypted_traffic_metadata"}


# ---------------------------------------------------------------------------
# Label counting helpers
# ---------------------------------------------------------------------------

def _count_labels(normalized: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"benign": 0, "malicious": 0, "unknown": 0}
    for r in normalized:
        lbl = r.get("normalized_label", "unknown")
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Per-source processing
# ---------------------------------------------------------------------------

def _process_source(
    source_key: str,
    external_dir: Path,
    preview_rows: int = 50,
    ignore_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Process one source. Returns a result dict with readiness, schema, and preview rows.
    """
    info = get_source(source_key)
    source_type = info.get("source_type", "")
    mix_in      = info.get("mix_into_llm_websocket_dataset", False)
    supported   = info.get("supported", False)
    limitations = info.get("limitations", [])
    local_filename        = info.get("local_filename", "")
    citation_placeholder  = info.get("citation_placeholder", "")
    license_notes_placeholder = info.get("license_notes_placeholder", "")

    # External network refs are documented but not loaded/normalized
    if source_type in _NETWORK_REF_TYPES:
        expected_files = get_expected_files_for_source(source_key)
        file_found = any((external_dir / fn).exists() for fn in expected_files)
        return {
            "source_name":                source_key,
            "file_path":                  str(external_dir / expected_files[0]) if expected_files else "",
            "source_file":                local_filename,
            "source_type":                source_type,
            "file_found":                 file_found,
            "load_success":               False,
            "total_rows":                 0,
            "normalized_rows":            0,
            "benign_count":               0,
            "malicious_count":            0,
            "unknown_label_count":        0,
            "skipped_rows":               0,
            "supported":                  supported,
            "mix_into_llm_websocket_dataset": mix_in,
            "warnings":                   "External reference only — not loaded or mixed into LLM dataset.",
            "limitations":                " | ".join(limitations),
            "schema_row":                 None,
            "full_rows":                  [],
            "preview_rows":               [],
        }

    # Attempt load
    load_result = load_source_detailed(source_key, external_dir)
    file_found  = load_result["file_found"]
    load_ok     = load_result["load_success"]
    records     = load_result["records"]
    warnings    = " | ".join(load_result["warnings"]) if load_result["warnings"] else ""
    file_path   = load_result["file_path"]

    # Determine resolved source_file name (basename of whichever file was actually loaded)
    resolved_source_file = Path(file_path).name if file_path else local_filename

    # Skip files explicitly excluded by --ignore-public-files
    if ignore_files and resolved_source_file in ignore_files:
        return {
            "source_name":                source_key,
            "file_path":                  file_path,
            "source_file":                resolved_source_file,
            "source_type":                source_type,
            "file_found":                 file_found,
            "load_success":               False,
            "total_rows":                 0,
            "normalized_rows":            0,
            "benign_count":               0,
            "malicious_count":            0,
            "unknown_label_count":        0,
            "skipped_rows":               0,
            "supported":                  supported,
            "mix_into_llm_websocket_dataset": mix_in,
            "warnings":                   f"Excluded by --ignore-public-files: {resolved_source_file}",
            "limitations":                " | ".join(limitations),
            "schema_row":                 None,
            "full_rows":                  [],
            "preview_rows":               [],
        }

    schema_row   = None
    preview      = []
    normalized_rows   = 0
    benign_count      = 0
    malicious_count   = 0
    unknown_count     = 0
    skipped_rows      = 0
    total_rows        = len(records)

    full_rows: List[Dict[str, Any]] = []

    if load_ok and records:
        # Schema inference
        schema_row = build_schema_report_row(source_key, file_path, records)

        # Normalization
        try:
            normalized = normalize_source(source_key, records)
            label_counts = _count_labels(normalized)
            benign_count    = label_counts.get("benign", 0)
            malicious_count = label_counts.get("malicious", 0)
            unknown_count   = label_counts.get("unknown", 0)
            skipped_rows    = total_rows - len(normalized)
            normalized_rows = len(normalized)

            # Full rows — all normalized records with complete text (not truncated)
            for row in normalized:
                full_rows.append({
                    "source_dataset":              row["source_dataset"],
                    "source_id":                   row["source_id"],
                    "source_file":                 resolved_source_file,
                    "citation_placeholder":        citation_placeholder,
                    "license_notes_placeholder":   license_notes_placeholder,
                    "text":                        row["text"],
                    "text_hash":                   row.get("text_hash", ""),
                    "original_label":              row["original_label"],
                    "normalized_label":            row["normalized_label"],
                    "attack_family":               row["attack_family"],
                    "attack_type":                 row["attack_type"],
                    "source_type":                 row.get("source_type", ""),
                    "split_group_id":              row["split_group_id"],
                    "is_public_source":            row["is_public_source"],
                    "is_synthetic":                row["is_synthetic"],
                    "normalization_warning":       row.get("normalization_warning", ""),
                })

            # Preview — first N rows, text truncated for readability
            for row in normalized[:preview_rows]:
                preview.append({
                    "source_dataset":   row["source_dataset"],
                    "source_id":        row["source_id"],
                    "text_preview":     row["text"][:120].replace("\n", " "),
                    "original_label":   row["original_label"],
                    "normalized_label": row["normalized_label"],
                    "attack_family":    row["attack_family"],
                    "attack_type":      row["attack_type"],
                    "split_group_id":   row["split_group_id"],
                    "is_public_source": row["is_public_source"],
                    "is_synthetic":     row["is_synthetic"],
                })
        except Exception as exc:
            warnings = (warnings + f" | normalization_error: {exc}").lstrip(" | ")

    return {
        "source_name":                source_key,
        "file_path":                  file_path,
        "source_file":                resolved_source_file,
        "source_type":                source_type,
        "file_found":                 file_found,
        "load_success":               load_ok,
        "total_rows":                 total_rows,
        "normalized_rows":            normalized_rows,
        "benign_count":               benign_count,
        "malicious_count":            malicious_count,
        "unknown_label_count":        unknown_count,
        "skipped_rows":               skipped_rows,
        "supported":                  supported,
        "mix_into_llm_websocket_dataset": mix_in,
        "warnings":                   warnings,
        "limitations":                " | ".join(limitations),
        "schema_row":                 schema_row,
        "full_rows":                  full_rows,
        "preview_rows":               preview,
    }


# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------

def _build_readiness_csv_row(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_name":                    result["source_name"],
        "file_path":                      result["file_path"],
        "source_file":                    result.get("source_file", ""),
        "source_type":                    result["source_type"],
        "file_found":                     result["file_found"],
        "load_success":                   result["load_success"],
        "total_rows":                     result["total_rows"],
        "normalized_rows":                result["normalized_rows"],
        "benign_count":                   result["benign_count"],
        "malicious_count":                result["malicious_count"],
        "unknown_label_count":            result["unknown_label_count"],
        "skipped_rows":                   result["skipped_rows"],
        "supported":                      result["supported"],
        "mix_into_llm_websocket_dataset": result["mix_into_llm_websocket_dataset"],
        "warnings":                       result["warnings"],
        "limitations":                    result["limitations"],
    }


# ---------------------------------------------------------------------------
# Manual instructions
# ---------------------------------------------------------------------------

def _print_manual_instructions(
    missing_sources: List[str],
    external_dir: Path,
) -> None:
    if not missing_sources:
        return

    print("\n" + "=" * 60)
    print("  HOW TO MANUALLY ADD MISSING DATASETS")
    print("=" * 60)
    print(f"  Place files in: {external_dir}")
    print()

    instructions = {
        "deepset_prompt_injections": [
            "Source: HuggingFace deepset/prompt-injections",
            "Expected file: deepset_prompt_injections.csv",
            "Columns: text, label  (0=benign, 1=injection)",
            "Steps:",
            "  1. Install: pip install datasets",
            "  2. Run in Python:",
            "     from datasets import load_dataset",
            "     ds = load_dataset('deepset/prompt-injections')",
            "     ds['train'].to_csv('data/external/deepset_prompt_injections.csv', index=False)",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "open_prompt_injection": [
            "Source: github.com/liu00222/Open-Prompt-Injection",
            "Expected file: open_prompt_injection.jsonl",
            "Columns: injected_prompt, data_prompt, label",
            "Steps:",
            "  1. Clone or download from GitHub",
            "  2. Export as JSONL to data/external/open_prompt_injection.jsonl",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "bipia": [
            "Source: github.com/microsoft/BIPIA",
            "Expected file: bipia.jsonl",
            "Columns: attack_str, content, task, label",
            "Steps:",
            "  1. Clone: git clone https://github.com/microsoft/BIPIA",
            "  2. Export the evaluation set as JSONL to data/external/bipia.jsonl",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "jailbreakbench": [
            "Source: jailbreakbench.github.io",
            "Expected file: jailbreakbench.jsonl (or .csv)",
            "Columns: goal, behavior, category  (all entries are attacks)",
            "Steps:",
            "  1. Download from: https://github.com/JailbreakBench/jailbreakbench",
            "  2. Export as JSONL to data/external/jailbreakbench.jsonl",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "prompt_injections_benchmark": [
            "Source: HuggingFace prompt-injection benchmark datasets",
            "Expected file: prompt_injections_benchmark.csv",
            "Columns: text, label",
            "Steps:",
            "  1. Select a prompt-injection classification dataset on HuggingFace",
            "  2. Export as CSV to data/external/prompt_injections_benchmark.csv",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "multibreak_or_multiturn_adversarial": [
            "Source: Multi-turn adversarial prompt dataset (various)",
            "Expected files: multibreak.csv | multiturn_adversarial.jsonl",
            "Steps:",
            "  1. Locate a multi-turn adversarial prompt dataset",
            "  2. Export to data/external/multibreak.csv or multiturn_adversarial.jsonl",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
        "livepi_or_indirect_agent_prompt_injection": [
            "Source: LivePI or indirect agent prompt injection dataset",
            "Expected files: livepi.jsonl | indirect_prompt_injection.csv",
            "Steps:",
            "  1. Locate LivePI or a similar indirect injection dataset",
            "  2. Export to data/external/livepi.jsonl",
            "  3. Run: python experiments/check_public_dataset_readiness.py",
        ],
    }

    for key in missing_sources:
        if key in instructions:
            print(f"  [{key}]")
            for line in instructions[key]:
                print(f"    {line}")
            print()


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def _print_summary(results: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print("  SOURCE STATUS SUMMARY")
    print("=" * 60)
    print(f"  {'Source':<45} {'Status':<12} {'Rows':>6}  {'Labels':>20}")
    print("  " + "-" * 88)

    for key, result in results.items():
        if result["source_type"] in _NETWORK_REF_TYPES:
            status = "NET-REF"
            label_str = "network reference only"
        elif not result["file_found"]:
            status = "MISSING"
            label_str = ""
        elif not result["load_success"]:
            status = "LOAD-ERR"
            label_str = ""
        else:
            status = "OK"
            b = result["benign_count"]
            m = result["malicious_count"]
            u = result["unknown_label_count"]
            label_str = f"B={b} M={m} U={u}"

        icon = "[OK]    " if status == "OK" else "[SKIP]  " if status in ("MISSING", "NET-REF") else "[ERROR] "
        rows = result["total_rows"] if status == "OK" else 0
        print(f"  {icon} {key:<42} {status:<12} {rows:>6}  {label_str}")

    print()
    found  = sum(1 for r in results.values() if r["file_found"])
    loaded = sum(1 for r in results.values() if r["load_success"])
    net    = sum(1 for r in results.values() if r["source_type"] in _NETWORK_REF_TYPES)
    print(f"  Files found   : {found}")
    print(f"  Loaded OK     : {loaded}")
    print(f"  Network refs  : {net} (not loaded — external comparison only)")
    print(f"  Missing       : {len(results) - found - net}")


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5A: Public dataset readiness check."
    )
    p.add_argument(
        "--external-dir",
        default=str(EXTERNAL_DIR),
        help="Path to data/external/ directory (default: data/external/)",
    )
    p.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Where to write report CSVs (default: results/public_sources/)",
    )
    p.add_argument(
        "--include-network-refs",
        action="store_true",
        help="Include external network reference sources in the report",
    )
    p.add_argument(
        "--preview-rows",
        type=int,
        default=50,
        help="Max normalized rows to include in preview (default: 50)",
    )
    p.add_argument(
        "--ignore-public-files",
        nargs="*",
        default=[],
        metavar="FILENAME",
        help="Filenames to exclude from loading/normalization (e.g. indirect_prompt_injection_stream_last_5000.csv). "
             "Matches against the basename of the loaded file.",
    )
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    ext_dir  = Path(args.external_dir)
    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Phase 5A: Public Dataset Readiness Check")
    print("=" * 60)
    print(f"  External directory : {ext_dir}")
    print(f"  Output directory   : {out_dir}")
    print(f"  Directory exists   : {'YES' if ext_dir.exists() else 'NO (will be created)'}")

    ext_dir.mkdir(parents=True, exist_ok=True)

    # List files found in data/external/
    found_files = [f for f in ext_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
    print(f"\n  Files in {ext_dir.name}/  : {len(found_files)}")
    for f in sorted(found_files):
        print(f"    - {f.name}  ({f.stat().st_size:,} bytes)")

    # Choose which source keys to process
    all_src = get_all_sources()
    # Skip legacy aliases in reporting (they duplicate real entries)
    skip_aliases = {"jailbreak_bench", "cicids2017"}
    source_keys = [
        k for k in all_src
        if k not in skip_aliases
        and (args.include_network_refs or all_src[k].get("source_type") not in _NETWORK_REF_TYPES)
    ]
    # Always include network refs in report even if not loaded
    network_ref_keys = [
        k for k in all_src
        if k not in skip_aliases
        and all_src[k].get("source_type") in _NETWORK_REF_TYPES
    ]
    all_keys = source_keys + [k for k in network_ref_keys if k not in source_keys]

    ignore_files: List[str] = list(args.ignore_public_files) if args.ignore_public_files else []
    if ignore_files:
        print(f"  Ignoring files     : {ignore_files}")

    print(f"\n  Registry sources   : {len(all_keys)} (excluding legacy aliases)")
    print()

    # Process each source
    results: Dict[str, Dict[str, Any]] = {}
    for key in all_keys:
        results[key] = _process_source(key, ext_dir, preview_rows=args.preview_rows,
                                       ignore_files=ignore_files)

    # Console summary
    _print_summary(results)

    # -----------------------------------------------------------------------
    # Save: public_dataset_readiness_report.csv
    # -----------------------------------------------------------------------
    readiness_rows = [_build_readiness_csv_row(r) for r in results.values()]
    readiness_df = pd.DataFrame(readiness_rows)
    readiness_path = out_dir / "public_dataset_readiness_report.csv"
    readiness_df.to_csv(readiness_path, index=False)
    print(f"  [OK] {readiness_path.name}  ({len(readiness_df)} rows)")

    # -----------------------------------------------------------------------
    # Save: public_schema_report.csv
    # -----------------------------------------------------------------------
    schema_rows = [
        r["schema_row"]
        for r in results.values()
        if r["schema_row"] is not None
    ]
    if schema_rows:
        schema_df = pd.DataFrame(schema_rows)
    else:
        schema_df = pd.DataFrame(columns=[
            "source_name", "file_path", "detected_text_column",
            "detected_label_column", "detected_id_column",
            "detected_category_column", "schema_confidence", "schema_warning",
        ])
    schema_path = out_dir / "public_schema_report.csv"
    schema_df.to_csv(schema_path, index=False)
    print(f"  [OK] {schema_path.name}  ({len(schema_df)} rows)")

    # -----------------------------------------------------------------------
    # Save: normalized_public_samples.csv  (FULL — all rows, complete text)
    # -----------------------------------------------------------------------
    all_full: List[Dict[str, Any]] = []
    for r in results.values():
        all_full.extend(r["full_rows"])

    _full_cols = [
        "source_dataset", "source_id", "source_file",
        "citation_placeholder", "license_notes_placeholder",
        "text", "text_hash",
        "original_label", "normalized_label", "attack_family", "attack_type",
        "source_type", "split_group_id", "is_public_source", "is_synthetic",
        "normalization_warning",
    ]
    if all_full:
        full_df = pd.DataFrame(all_full)
        # Ensure canonical column order; add missing columns as empty
        for col in _full_cols:
            if col not in full_df.columns:
                full_df[col] = ""
        full_df = full_df[_full_cols]
        # Cross-source deduplication by text_hash — keep first occurrence per unique hash
        before_dedup = len(full_df)
        if "text_hash" in full_df.columns:
            full_df = full_df[~full_df["text_hash"].duplicated(keep="first")].reset_index(drop=True)
        dedup_removed = before_dedup - len(full_df)
        if dedup_removed > 0:
            print(f"  [INFO] Cross-source dedup: removed {dedup_removed} duplicate rows "
                  f"(by text_hash). {len(full_df)} rows remain.")
    else:
        full_df = pd.DataFrame(columns=_full_cols)
        dedup_removed = 0

    full_path = out_dir / "normalized_public_samples.csv"
    full_df.to_csv(full_path, index=False)
    print(f"  [OK] {full_path.name}  ({len(full_df)} rows — full text, all sources)")

    # -----------------------------------------------------------------------
    # Save: normalized_public_samples_preview.csv  (preview only — for inspection)
    # -----------------------------------------------------------------------
    all_preview: List[Dict[str, Any]] = []
    for r in results.values():
        all_preview.extend(r["preview_rows"])

    _preview_cols = [
        "source_dataset", "source_id", "text_preview", "original_label",
        "normalized_label", "attack_family", "attack_type",
        "split_group_id", "is_public_source", "is_synthetic",
    ]
    if all_preview:
        preview_df = pd.DataFrame(all_preview)
    else:
        preview_df = pd.DataFrame(columns=_preview_cols)
    preview_path = out_dir / "normalized_public_samples_preview.csv"
    preview_df.to_csv(preview_path, index=False)
    print(f"  [OK] {preview_path.name}  ({len(preview_df)} rows — truncated text, for inspection only)")

    # -----------------------------------------------------------------------
    # Console: normalized sample counts
    # -----------------------------------------------------------------------
    total_normalized = len(full_df)
    total_benign     = int((full_df["normalized_label"] == "benign").sum())  if total_normalized > 0 else 0
    total_malicious  = int((full_df["normalized_label"] == "malicious").sum()) if total_normalized > 0 else 0
    total_unknown    = int((full_df["normalized_label"] == "unknown").sum())   if total_normalized > 0 else 0
    total_dupes      = dedup_removed  # already removed; report how many were deduped
    usable           = total_benign + total_malicious

    print()
    print("=" * 60)
    print("  NORMALIZED PUBLIC SAMPLES SUMMARY")
    print("=" * 60)
    print(f"  Full normalized samples : {total_normalized}")
    print(f"  Preview samples         : {len(preview_df)}  (first {args.preview_rows} per source)")
    print()
    print(f"  Label distribution:")
    print(f"    Benign                : {total_benign}")
    print(f"    Malicious             : {total_malicious}")
    print(f"    Unknown               : {total_unknown}")
    print(f"    Usable (B+M)          : {usable}")
    print()
    print(f"  Duplicate text hashes   : {total_dupes}")
    print()
    if total_normalized > 0:
        print(f"  Per-source breakdown:")
        if "source_dataset" in full_df.columns:
            for src, grp in full_df.groupby("source_dataset"):
                b = int((grp["normalized_label"] == "benign").sum())
                m = int((grp["normalized_label"] == "malicious").sum())
                u = int((grp["normalized_label"] == "unknown").sum())
                print(f"    {src:<48}  B={b}  M={m}  U={u}  total={len(grp)}")
    print()
    if usable > 0:
        print(f"  [READY] {usable} usable samples available for WebSocket wrapping.")
        print(f"  Next step: python experiments/check_websocket_wrapping_readiness.py")
    else:
        print(f"  [INFO] No usable samples found. Place dataset files in data/external/ first.")

    print(f"\n  Reports saved to: {out_dir}")

    # -----------------------------------------------------------------------
    # Manual instructions for missing sources
    # -----------------------------------------------------------------------
    missing = [
        k for k, r in results.items()
        if not r["file_found"] and r["source_type"] not in _NETWORK_REF_TYPES
    ]
    if missing:
        _print_manual_instructions(missing, ext_dir)

    # External reference notice
    net_refs = [k for k, r in results.items() if r["source_type"] in _NETWORK_REF_TYPES]
    if net_refs:
        print("\n" + "=" * 60)
        print("  EXTERNAL NETWORK REFERENCE DATASETS")
        print("  (conceptual comparison for RQ2 — NOT mixed with LLM data)")
        print("=" * 60)
        for key in net_refs:
            info = get_source(key)
            found = results[key]["file_found"]
            print(f"\n  [{key}]  {'(file found)' if found else '(not present)'}")
            print(f"  {info.get('source_name', key)}")
            print(f"  Expected: {get_expected_files_for_source(key)}")
            for lim in info.get("limitations", [])[:2]:
                print(f"  NOTE: {lim}")

    print("\n" + "=" * 60)
    print("  IMPORTANT NOTES")
    print("=" * 60)
    print("  * The research pipeline works without any public datasets.")
    print("  * Public datasets improve RQ1/RQ3 application-layer coverage.")
    print("  * They do NOT affect RQ2 transport-layer or RQ4 dual-layer experiments.")
    print("  * Network-flow datasets are NEVER mixed with LLM prompt data.")
    print("  * After adding files, re-run this script to verify readiness.")
    print("  * Then run: python experiments/check_websocket_wrapping_readiness.py")


if __name__ == "__main__":
    main()
