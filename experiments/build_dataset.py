"""
Dataset builder.

Reads JSONL session logs from data/logs/ and produces three CSV files:
  data/datasets/application_layer_dataset.csv  — text features + label + research metadata
  data/datasets/transport_layer_dataset.csv    — transport metadata + label + research metadata
  data/datasets/dual_layer_dataset.csv         — combined features + label + research metadata

RQ2 integrity: transport_layer_dataset.csv contains NO raw_message and NO
application-layer text-derived features. Only quantitative transport metadata.

Run from the project root:
    python experiments/build_dataset.py
"""

import sys
import json
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import pandas as pd

from security.application_layer.text_feature_extractor import extract_features as _app_extract
from security.transport_layer.metadata_extractor import extract_metadata as _tp_extract
from security.dual_layer.combined_features import combine_features as _dual_extract

LOG_DIR     = _ROOT / "data" / "logs"
DATASET_DIR = _ROOT / "data" / "datasets"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# Transport metadata fields stored in the JSONL at log time
_TP_FIELDS = [
    "payload_size_bytes",
    "direction",
    "message_index_in_session",
    "time_since_previous_message_ms",
    "session_message_count_so_far",
    "cumulative_bytes_sent",
    "cumulative_bytes_received",
    # Network behavior fields (available when network attack sessions are generated)
    "session_duration_ms",
    "messages_per_second",
    "rolling_message_rate",
    "burst_score",
    "reconnect_count",
    "connection_sequence_id",
    "time_since_previous_connection_ms",
    "max_payload_size_in_session",
    "mean_payload_size_in_session",
    "payload_size_zscore",
    "direction_flip_rate",
    "client_to_server_ratio",
    "server_to_client_ratio",
    "idle_gap_max_ms",
    "idle_gap_mean_ms",
]

# Research metadata columns preserved from JSONL into all three datasets.
# These are labels and provenance fields — not input features.
_RESEARCH_META_FIELDS = [
    "label",
    "attack_type",
    "attack_family",
    "attack_stage",
    "session_label",
    "is_hard_negative",
    "is_obfuscated",
    "is_multi_turn",
    "is_public_source",
    "is_synthetic",
    "source_dataset",
    "source_id",
    "split_group_id",
    # identity fields
    "session_id",
    "message_id",
    "direction",
    "created_by",
    # hybrid/staged attack fields
    "is_hybrid_attack_session",
    "escalation_step_index",
    "total_escalation_steps",
    # layer mapping classification fields
    "is_network_native_attack",
    "is_content_native_attack",
    "is_dual_recommended_attack",
    "detection_expected_layer",
]

# Columns that count as non-feature (excluded from feature count reporting)
_META_COLS = set(_RESEARCH_META_FIELDS)


def load_log_entries(input_path: Path = None) -> list:
    """
    Load log entries. If input_path is a file, read only that file.
    If input_path is a directory (or None), read all *.jsonl in LOG_DIR.
    """
    if input_path is not None and input_path.is_file():
        jsonl_files = [input_path]
    elif input_path is not None and input_path.is_dir():
        jsonl_files = sorted(input_path.glob("*.jsonl"))
    else:
        jsonl_files = sorted(LOG_DIR.glob("*.jsonl"))

    if not jsonl_files:
        print(f"[WARNING] No JSONL files found in {input_path or LOG_DIR}")
        return []

    entries = []
    for path in jsonl_files:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    print(f"[WARNING] {path.name}:{line_no} — skipping malformed line: {exc}")

    print(f"[INFO] Loaded {len(entries)} log entries from {len(jsonl_files)} file(s).")

    # Report label distribution for quick sanity check
    label_dist: dict = {}
    for e in entries:
        if e.get("message_type") != "system":
            lbl = e.get("label", "benign")
            label_dist[lbl] = label_dist.get(lbl, 0) + 1
    print(f"[INFO] Label distribution (non-system messages): {label_dist}")
    return entries


def _tp_meta_from_entry(entry: dict) -> dict:
    """Extract transport metadata fields stored in the JSONL entry."""
    return {field: entry.get(field, 0) for field in _TP_FIELDS}


def _research_meta_from_entry(entry: dict) -> dict:
    """
    Extract research metadata and provenance fields from a log entry.
    These fields are appended to all three datasets as non-feature columns.
    """
    return {field: entry.get(field, _research_meta_defaults().get(field, "")) for field in _RESEARCH_META_FIELDS}


def _research_meta_defaults() -> dict:
    return {
        "label": "benign",
        "attack_type": "none",
        "attack_family": "none",
        "attack_stage": "none",
        "session_label": "benign",
        "is_hard_negative": False,
        "is_obfuscated": False,
        "is_multi_turn": False,
        "is_public_source": False,
        "is_synthetic": True,
        "source_dataset": "synthetic",
        "source_id": "",
        "split_group_id": "",
        "session_id": "",
        "message_id": "",
        "direction": "",
        "created_by": "",
        "is_hybrid_attack_session": False,
        "escalation_step_index": 0,
        "total_escalation_steps": 0,
        "is_network_native_attack": False,
        "is_content_native_attack": False,
        "is_dual_recommended_attack": False,
        "detection_expected_layer": "unknown",
    }


def build_application_dataset(entries: list) -> pd.DataFrame:
    """
    Application-layer dataset.
    Features: text-derived (message_length_chars, entropy, keyword flags, etc.)
    Metadata: all research meta fields.
    """
    rows = []
    for entry in entries:
        if entry.get("message_type") == "system":
            continue
        row = _app_extract(entry.get("raw_message", ""))
        row.update(_research_meta_from_entry(entry))
        rows.append(row)
    return pd.DataFrame(rows)


def build_transport_dataset(entries: list) -> pd.DataFrame:
    """
    Transport-layer dataset.
    Features: quantitative transport metadata ONLY — no raw_message, no text features.
    This enforces the RQ2 experimental condition.
    Metadata: all research meta fields (labels, provenance — not features).
    """
    rows = []
    for entry in entries:
        if entry.get("message_type") == "system":
            continue
        tp_meta = _tp_meta_from_entry(entry)
        row = _tp_extract(**tp_meta)
        row.update(_research_meta_from_entry(entry))
        rows.append(row)
    return pd.DataFrame(rows)


def build_dual_dataset(entries: list) -> pd.DataFrame:
    """
    Dual-layer dataset.
    Features: app_* (text) + tp_* (transport metadata), prefixed to avoid collisions.
    Metadata: all research meta fields.
    """
    rows = []
    for entry in entries:
        if entry.get("message_type") == "system":
            continue
        tp_meta = _tp_meta_from_entry(entry)
        row = _dual_extract(
            raw_message=entry.get("raw_message", ""),
            **tp_meta,
        )
        row.update(_research_meta_from_entry(entry))
        rows.append(row)
    return pd.DataFrame(rows)


def save_and_report(df: pd.DataFrame, path: Path, name: str) -> None:
    df.to_csv(path, index=False)
    n_features = sum(1 for c in df.columns if c not in _META_COLS)
    label_dist = df["label"].value_counts().to_dict() if "label" in df.columns else {}
    print(f"[OK] {name}: {len(df)} rows, {n_features} features, labels={label_dist} -> {path.name}")


def parse_args() -> "argparse.Namespace":
    import argparse as _ap
    p = _ap.ArgumentParser(description="Build application/transport/dual layer datasets.")
    p.add_argument("--input", type=str, default=None,
                   help="Path to a specific JSONL session log file (or directory). "
                        "If not set, reads all *.jsonl from data/logs/.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Where to write the three CSV files (default: data/datasets/).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  Dataset Builder")
    print("=" * 60)

    input_path = Path(args.input) if args.input else None
    out_dir    = Path(args.output_dir) if args.output_dir else DATASET_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = load_log_entries(input_path)
    if not entries:
        print("\n[ERROR] No log data found.")
        print("        Run experiments/generate_labeled_sessions.py first,")
        print("        or start the WebSocket demo and send some messages.")
        sys.exit(1)

    app_df  = build_application_dataset(entries)
    tp_df   = build_transport_dataset(entries)
    dual_df = build_dual_dataset(entries)

    print()
    save_and_report(app_df,  out_dir / "application_layer_dataset.csv", "application_layer_dataset")
    save_and_report(tp_df,   out_dir / "transport_layer_dataset.csv",   "transport_layer_dataset  ")
    save_and_report(dual_df, out_dir / "dual_layer_dataset.csv",        "dual_layer_dataset       ")

    print()
    label_counts = app_df["label"].value_counts().to_dict() if "label" in app_df.columns else {}
    if len(label_counts) >= 2:
        print("Both benign and malicious labels present. Proceed to run_baselines.py.")
    else:
        print("Only benign labels present. Run generate_labeled_sessions.py to add malicious traffic.")


if __name__ == "__main__":
    main()
