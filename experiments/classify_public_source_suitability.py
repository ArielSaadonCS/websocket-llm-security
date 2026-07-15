"""
Classify public dataset sources by suitability for this research (Phase 5A, Part E).

Reads the readiness report produced by check_public_dataset_readiness.py and
assigns each source a suitability status:

  ready_for_llm_websocket_wrapping  — text present, labels usable, can wrap
  needs_manual_schema_mapping       — file exists but schema inference uncertain
  documentation_only                — useful conceptually, not directly integrated
  external_network_reference_only   — network flow data; RQ2 comparison only
  unavailable                       — file not found

Saves:
  results/public_sources/public_source_suitability.csv

Usage:
    python experiments/classify_public_source_suitability.py
    python experiments/classify_public_source_suitability.py --readiness-report <path>
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import pandas as pd

from experiments.dataset_sources.source_registry import get_all_sources, get_source

OUTPUT_DIR       = _ROOT / "results" / "public_sources"
DEFAULT_READINESS = OUTPUT_DIR / "public_dataset_readiness_report.csv"

# Source types that are external references only
_NETWORK_REF_TYPES = {"external_network_reference", "encrypted_traffic_metadata"}


# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------

def _classify_source(
    source_key: str,
    readiness: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Classify one source. readiness is None if no readiness data exists for this key.
    """
    try:
        info = get_source(source_key)
    except KeyError:
        return _make_row(
            source_name=source_key,
            status="unavailable",
            reason="Source key not found in registry.",
            recommended_action="Check source_registry.py for correct key name.",
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    source_type = info.get("source_type", "")
    mix_in      = info.get("mix_into_llm_websocket_dataset", False)
    supported   = info.get("supported", False)

    # External network references
    if source_type in _NETWORK_REF_TYPES:
        file_found = readiness["file_found"] if readiness else False
        return _make_row(
            source_name=source_key,
            status="external_network_reference_only",
            reason=(
                "Network flow dataset; schema incompatible with LLM prompt features. "
                "Used for RQ2 conceptual comparison only, not mixed with LLM data."
            ),
            recommended_action=(
                "Use as conceptual reference in RQ2 discussion. "
                "Do not mix into the LLM WebSocket dataset. "
                + ("File present — verify schema before citing." if file_found
                   else "Place file in data/external/ if available.")
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=file_found,
        )

    if readiness is None:
        return _make_row(
            source_name=source_key,
            status="unavailable",
            reason="File not found and no readiness report entry.",
            recommended_action=(
                "Place dataset file in data/external/. "
                "See docs/public_datasets.md for manual instructions. "
                "Then re-run: python experiments/check_public_dataset_readiness.py"
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    file_found   = readiness.get("file_found", False)
    load_success = readiness.get("load_success", False)
    total_rows   = int(readiness.get("total_rows", 0))
    norm_rows    = int(readiness.get("normalized_rows", 0))
    malicious    = int(readiness.get("malicious_count", 0))
    benign       = int(readiness.get("benign_count", 0))
    unknown      = int(readiness.get("unknown_label_count", 0))
    warnings     = str(readiness.get("warnings", ""))
    supported    = readiness.get("supported", supported)
    mix_in       = readiness.get("mix_into_llm_websocket_dataset", mix_in)

    # --- Not found ---
    if not file_found:
        return _make_row(
            source_name=source_key,
            status="unavailable",
            reason="Expected file not found in data/external/.",
            recommended_action=(
                "Place the dataset file in data/external/. "
                "See docs/public_datasets.md for manual placement instructions."
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    # --- Found but failed to load ---
    if not load_success:
        return _make_row(
            source_name=source_key,
            status="needs_manual_schema_mapping",
            reason=f"File found but could not be loaded. Warnings: {warnings}",
            recommended_action=(
                "Verify file format (CSV or JSONL), encoding (UTF-8), "
                "and that rows are non-empty. Check warnings in readiness report."
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    # --- Low schema confidence ---
    if "schema_confidence:low" in warnings or "schema:Could not identify" in warnings:
        return _make_row(
            source_name=source_key,
            status="needs_manual_schema_mapping",
            reason=(
                f"File loaded ({total_rows} rows) but schema inference confidence is low. "
                f"Warnings: {warnings}"
            ),
            recommended_action=(
                "Manually verify column names in source_registry.py "
                "(text_column, label_column). Then re-run readiness check."
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    # --- Loaded but no usable labels ---
    usable = malicious + benign
    if usable == 0 and unknown > 0:
        return _make_row(
            source_name=source_key,
            status="needs_manual_schema_mapping",
            reason=(
                f"File loaded ({total_rows} rows) but all {unknown} labels are 'unknown'. "
                "Label column may be missing or schema mapping may be incomplete."
            ),
            recommended_action=(
                "Check label_mapping in source_registry.py. "
                "If dataset has no labels, set default_label='malicious' if all-attack, "
                "or 'benign' if all-benign."
            ),
            can_use_in_final=False,
            can_wrap=False,
            can_use_network_comparison=False,
        )

    # --- Ready ---
    has_text   = norm_rows > 0
    has_labels = usable > 0
    can_wrap   = has_text and has_labels and mix_in and supported

    if can_wrap:
        reason = (
            f"File loaded, schema inferred, {norm_rows} normalized rows, "
            f"B={benign} M={malicious} U={unknown}. "
            "Ready to be wrapped into WebSocket sessions."
        )
        status = "ready_for_llm_websocket_wrapping"
        action = (
            "Run: python experiments/generate_labeled_sessions.py --use-public-sources "
            "to include this source in the labeled dataset."
        )
    else:
        reason = (
            f"File present and loaded ({norm_rows} normalized rows) but marked "
            f"supported={supported}, mix_into_llm_websocket_dataset={mix_in}."
        )
        status = "documentation_only"
        action = (
            "Update source_registry.py flags (supported, mix_into_llm_websocket_dataset) "
            "if you want to include this source in the main dataset."
        )

    return _make_row(
        source_name=source_key,
        status=status,
        reason=reason,
        recommended_action=action,
        can_use_in_final=can_wrap,
        can_wrap=can_wrap,
        can_use_network_comparison=False,
    )


def _make_row(
    source_name: str,
    status: str,
    reason: str,
    recommended_action: str,
    can_use_in_final: bool,
    can_wrap: bool,
    can_use_network_comparison: bool,
) -> Dict[str, Any]:
    return {
        "source_name":                        source_name,
        "status":                             status,
        "reason":                             reason,
        "recommended_next_action":            recommended_action,
        "can_use_in_final_experiments":       can_use_in_final,
        "can_wrap_as_websocket_sessions":     can_wrap,
        "can_use_for_external_network_comparison": can_use_network_comparison,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5A Part E: Classify public source suitability."
    )
    p.add_argument(
        "--readiness-report",
        default=str(DEFAULT_READINESS),
        help="Path to public_dataset_readiness_report.csv",
    )
    p.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for output CSV",
    )
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    readiness_path = Path(args.readiness_report)

    print("=" * 60)
    print("  Phase 5A: Public Source Suitability Classification")
    print("=" * 60)

    # Load readiness report if it exists
    readiness_map: Dict[str, Dict[str, Any]] = {}
    if readiness_path.exists():
        try:
            df_r = pd.read_csv(readiness_path)
            for _, row in df_r.iterrows():
                key = str(row["source_name"])
                readiness_map[key] = row.to_dict()
            print(f"  Readiness report  : {readiness_path} ({len(df_r)} rows)")
        except Exception as exc:
            print(f"  [WARNING] Could not load readiness report: {exc}")
            print(f"  Run check_public_dataset_readiness.py first.")
    else:
        print(f"  [INFO] No readiness report found at {readiness_path}.")
        print(f"         Run: python experiments/check_public_dataset_readiness.py")
        print(f"         Classifying from registry only (all will be 'unavailable').")

    # Classify each source in the registry
    skip_aliases = {"jailbreak_bench", "cicids2017"}
    all_src = get_all_sources()
    rows: List[Dict[str, Any]] = []

    for key in all_src:
        if key in skip_aliases:
            continue
        readiness = readiness_map.get(key)
        row = _classify_source(key, readiness)
        rows.append(row)

    # Save
    df_out = pd.DataFrame(rows)
    out_path = out_dir / "public_source_suitability.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\n  [OK] {out_path.name}  ({len(df_out)} rows)")

    # Console summary
    print("\n" + "=" * 60)
    print("  SUITABILITY SUMMARY")
    print("=" * 60)
    status_counts: Dict[str, int] = {}
    for row in rows:
        s = row["status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    for status, count in sorted(status_counts.items()):
        print(f"  {status:<42} : {count}")

    print()
    ready = [r["source_name"] for r in rows if r["status"] == "ready_for_llm_websocket_wrapping"]
    unavailable = [r["source_name"] for r in rows if r["status"] == "unavailable"]
    needs_map   = [r["source_name"] for r in rows if r["status"] == "needs_manual_schema_mapping"]

    if ready:
        print(f"  Sources ready for wrapping  : {ready}")
    else:
        print("  Sources ready for wrapping  : none")
        print("  -> Place public dataset files in data/external/ and re-run readiness check.")

    if needs_map:
        print(f"  Needs schema mapping        : {needs_map}")

    print(f"\n  Saved to: {out_path}")


if __name__ == "__main__":
    main()
