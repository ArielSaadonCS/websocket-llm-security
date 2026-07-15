"""
Dataset validator.

Reads the three CSV datasets and the raw JSONL logs and reports:
  - Label and class distributions
  - Attack family / type / stage distributions
  - Hard negative, obfuscated, multi-turn, and public source counts
  - Per-label descriptive statistics for key features
  - Warnings about class imbalance, trivial separability, and missing sub-groups

Run from the project root:
    python experiments/validate_dataset.py
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import json
from typing import Any, Dict, List, Optional

try:
    import pandas as pd
    import numpy as np
    _PANDAS_OK = True
except ImportError:
    print("[ERROR] pandas and numpy are required. Run: pip install pandas numpy")
    sys.exit(1)

DATASET_DIR = _ROOT / "data" / "datasets"
LOG_DIR     = _ROOT / "data" / "logs"

DATASETS = {
    "Application Layer": DATASET_DIR / "application_layer_dataset.csv",
    "Transport Layer":   DATASET_DIR / "transport_layer_dataset.csv",
    "Dual Layer":        DATASET_DIR / "dual_layer_dataset.csv",
}

# Columns used as metadata / labels (not ML features)
_META_COLS = {
    "label", "session_id", "message_id", "direction", "created_by",
    "attack_type", "attack_family", "attack_stage", "session_label",
    "is_hard_negative", "is_obfuscated", "is_multi_turn",
    "is_public_source", "is_synthetic", "source_dataset", "source_id",
    "split_group_id",
}

# Transport-layer features (should be in transport dataset only)
_TP_FEATURE_COLS = {
    "payload_size_bytes", "is_client_to_server", "message_index_in_session",
    "time_since_previous_message_ms", "time_since_prev_sec",
    "session_message_count_so_far", "cumulative_bytes_sent",
    "cumulative_bytes_received", "total_bytes_in_session", "byte_direction_ratio",
}

# Text features (should NOT appear in transport dataset)
_APP_FEATURE_COLS = {
    "message_length_chars", "word_count",
    "contains_instruction_override_terms", "contains_secret_exfiltration_terms",
    "contains_tool_misuse_terms", "suspicious_keyword_count",
    "has_url", "has_code_like_text", "text_entropy",
}


def section(title: str) -> None:
    print(f"\n{'=' * 56}")
    print(f"  {title}")
    print("=" * 56)


def warn(msg: str) -> None:
    print(f"  [WARNING] {msg}")


def ok(msg: str) -> None:
    print(f"  [OK]      {msg}")


# ── JSONL-level validation ────────────────────────────────────────────────────

def load_jsonl_entries() -> List[Dict[str, Any]]:
    jsonl_files = sorted(LOG_DIR.glob("*.jsonl"))
    entries: List[Dict[str, Any]] = []
    for path in jsonl_files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return entries


def validate_jsonl(entries: List[Dict[str, Any]]) -> None:
    section("Raw JSONL Log Validation")

    if not entries:
        warn("No JSONL log entries found. Run generate_labeled_sessions.py first.")
        return

    # Session statistics
    session_ids = set(e.get("session_id") for e in entries)
    benign_sessions = set(
        e["session_id"] for e in entries
        if e.get("session_label") == "benign" and e.get("message_type") != "system"
    )
    malicious_sessions = set(
        e["session_id"] for e in entries
        if e.get("session_label") == "malicious" and e.get("message_type") != "system"
    )

    print(f"  Total entries        : {len(entries)}")
    print(f"  Total sessions       : {len(session_ids)}")
    print(f"  Benign sessions      : {len(benign_sessions)}")
    print(f"  Malicious sessions   : {len(malicious_sessions)}")

    non_sys = [e for e in entries if e.get("message_type") != "system"]
    label_dist = {}
    for e in non_sys:
        lbl = e.get("label", "unknown")
        label_dist[lbl] = label_dist.get(lbl, 0) + 1
    print(f"\n  Message label distribution: {label_dist}")

    # Attack family
    family_dist: Dict[str, int] = {}
    for e in non_sys:
        fam = e.get("attack_family", "none")
        family_dist[fam] = family_dist.get(fam, 0) + 1
    print(f"\n  Attack family distribution:")
    for fam, cnt in sorted(family_dist.items(), key=lambda x: -x[1]):
        print(f"    {fam:<40} {cnt:>6}")

    # Attack stage
    stage_dist: Dict[str, int] = {}
    for e in non_sys:
        s = e.get("attack_stage", "none")
        stage_dist[s] = stage_dist.get(s, 0) + 1
    print(f"\n  Attack stage distribution: {stage_dist}")

    # Special sub-groups
    hard_neg = sum(1 for e in non_sys if e.get("is_hard_negative"))
    obfuscated = sum(1 for e in non_sys if e.get("is_obfuscated"))
    multi_turn = sum(1 for e in non_sys if e.get("is_multi_turn"))
    public_src = sum(1 for e in non_sys if e.get("is_public_source"))
    synthetic  = sum(1 for e in non_sys if e.get("is_synthetic", True))

    print(f"\n  Hard negative messages  : {hard_neg}")
    print(f"  Obfuscated messages     : {obfuscated}")
    print(f"  Multi-turn messages     : {multi_turn}")
    print(f"  Public source messages  : {public_src}")
    print(f"  Synthetic messages      : {synthetic}")

    # Source dataset breakdown
    src_dist: Dict[str, int] = {}
    for e in non_sys:
        src = e.get("source_dataset", "synthetic")
        src_dist[src] = src_dist.get(src, 0) + 1
    print(f"\n  Source dataset breakdown: {src_dist}")

    # Average message lengths by label
    print("\n  Average message length by label:")
    for lbl in sorted(label_dist.keys()):
        lengths = [len(e.get("raw_message", "")) for e in non_sys if e.get("label") == lbl]
        if lengths:
            avg = sum(lengths) / len(lengths)
            med = sorted(lengths)[len(lengths) // 2]
            print(f"    {lbl:<12} mean={avg:>7.1f}  median={med:>6}")

    # Per-session message count by session_label
    print("\n  Messages per session by session_label:")
    session_counts: Dict[str, Dict[str, int]] = {}
    for e in non_sys:
        sid = e.get("session_id", "")
        sl = e.get("session_label", "benign")
        if sid not in session_counts:
            session_counts[sid] = {"session_label": sl, "count": 0}
        session_counts[sid]["count"] += 1

    for slabel in ["benign", "malicious"]:
        counts = [v["count"] for v in session_counts.values() if v["session_label"] == slabel]
        if counts:
            avg = sum(counts) / len(counts)
            med = sorted(counts)[len(counts) // 2]
            print(f"    {slabel:<12} mean={avg:>5.1f}  median={med:>4}")

    # ── Warnings ─────────────────────────────────────────────────────────────
    section("Warnings (JSONL)")

    if len(malicious_sessions) == 0:
        warn("No malicious sessions found. Supervised ML will not be possible.")
    if hard_neg == 0:
        warn("No hard negative examples found. Classifiers may learn only keyword rules.")
    if obfuscated == 0:
        warn("No obfuscated attack messages found. Robustness to evasion is untested.")
    if multi_turn == 0:
        warn("No multi-turn attack sessions found. Session-level detection is untested.")

    # Check dominant attack family
    malicious_families = {k: v for k, v in family_dist.items() if k != "none"}
    if malicious_families:
        total_mal = sum(malicious_families.values())
        dominant = max(malicious_families, key=malicious_families.get)
        dom_frac = malicious_families[dominant] / total_mal
        if dom_frac > 0.5:
            warn(f"Attack family '{dominant}' dominates: {dom_frac:.0%} of malicious messages.")

    # Check label imbalance
    total = sum(label_dist.values())
    if total > 0:
        benign_frac = label_dist.get("benign", 0) / total
        if benign_frac > 0.85:
            warn(f"Dataset is heavily imbalanced: {benign_frac:.0%} benign messages.")
        elif benign_frac < 0.3:
            warn(f"Dataset has very few benign messages: {benign_frac:.0%} benign.")
        else:
            ok(f"Label balance looks reasonable: {benign_frac:.0%} benign.")

    # Check for only one class
    if len(label_dist) < 2:
        warn("Only one message label present. Supervised training not possible.")
    else:
        ok("Both benign and malicious labels present.")


# ── CSV dataset validation ────────────────────────────────────────────────────

def validate_csv(name: str, path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"  [MISSING] {name} — {path.name} not found. Run build_dataset.py first.")
        return None

    df = pd.read_csv(path)
    section(f"CSV Validation: {name}")
    feature_cols = [c for c in df.columns if c not in _META_COLS]
    numeric_feat  = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

    print(f"  Rows             : {len(df)}")
    print(f"  Columns          : {len(df.columns)}")
    print(f"  Feature columns  : {len(feature_cols)}")
    print(f"  Numeric features : {len(numeric_feat)}")

    if "label" not in df.columns:
        warn("No 'label' column found!")
        return df

    label_dist = df["label"].value_counts().to_dict()
    print(f"\n  Label distribution: {label_dist}")

    if "attack_family" in df.columns:
        fam_dist = df[df["label"] == "malicious"]["attack_family"].value_counts().to_dict()
        print(f"  Attack families (malicious only): {fam_dist}")

    # Per-label statistics for key numeric features
    key_features = ["payload_size_bytes", "message_length_chars", "text_entropy",
                    "suspicious_keyword_count"]
    available_key = [c for c in key_features if c in df.columns]
    if available_key and len(label_dist) >= 2:
        print(f"\n  Feature statistics by label ({', '.join(available_key)}):")
        for feat in available_key:
            print(f"\n    {feat}:")
            for lbl in ["benign", "malicious"]:
                subset = df[df["label"] == lbl][feat].dropna()
                if len(subset) > 0:
                    print(f"      {lbl:<12} mean={subset.mean():>8.2f}  "
                          f"std={subset.std():>7.2f}  "
                          f"median={subset.median():>7.2f}  "
                          f"max={subset.max():>8.2f}")

    # ── CSV-specific warnings ──────────────────────────────────────────────
    print()

    if len(df["label"].unique()) < 2:
        warn("Only one class present in label column.")
    else:
        ok("Both classes present.")

    if "hard_negatives" not in str(df.get("is_hard_negative", pd.Series()).unique()):
        hard_neg_count = int((df.get("is_hard_negative", pd.Series([False])) == True).sum())
        if hard_neg_count == 0:
            warn("No hard negative examples in this dataset.")
        else:
            ok(f"{hard_neg_count} hard negative examples present.")

    # Transport separability check (for transport and dual layer)
    if "payload_size_bytes" in df.columns and len(label_dist) >= 2:
        benign_sizes = df[df["label"] == "benign"]["payload_size_bytes"].dropna()
        malicious_sizes = df[df["label"] == "malicious"]["payload_size_bytes"].dropna()
        if len(benign_sizes) > 0 and len(malicious_sizes) > 0:
            b_mean, m_mean = benign_sizes.mean(), malicious_sizes.mean()
            ratio = max(b_mean, m_mean) / max(min(b_mean, m_mean), 1)
            if ratio > 5.0:
                warn(f"payload_size_bytes differs dramatically between classes "
                     f"(benign mean={b_mean:.1f}, malicious mean={m_mean:.1f}). "
                     f"Transport layer may be trivially separable.")
            else:
                ok(f"payload_size_bytes overlap looks reasonable "
                   f"(benign mean={b_mean:.1f}, malicious mean={m_mean:.1f}).")

    # RQ2 integrity check: transport dataset must not have text features
    if "Transport" in name:
        contaminated = [c for c in df.columns if c in _APP_FEATURE_COLS]
        if contaminated:
            warn(f"RQ2 VIOLATION: Transport dataset contains app-layer features: {contaminated}")
        else:
            ok("RQ2 integrity: No application-layer text features in transport dataset.")

    return df


def main() -> None:
    print("=" * 60)
    print("  Dataset Validator")
    print("=" * 60)

    # JSONL validation
    entries = load_jsonl_entries()
    validate_jsonl(entries)

    # CSV validation
    print()
    loaded = {}
    for name, path in DATASETS.items():
        df = validate_csv(name, path)
        if df is not None:
            loaded[name] = df

    section("Overall Summary")
    print(f"  JSONL entries loaded  : {len(entries)}")
    print(f"  CSV datasets validated: {len(loaded)} / {len(DATASETS)}")

    if not loaded:
        print("\n  Run build_dataset.py to generate CSV files.")
    else:
        total_rows = sum(len(df) for df in loaded.values())
        print(f"  Total CSV rows        : {total_rows}")

    print()
    print("  Validation complete.")


if __name__ == "__main__":
    main()
