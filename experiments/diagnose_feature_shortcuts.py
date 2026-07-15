"""
Feature shortcut and data leakage diagnostics.

Reads the three CSV datasets and reports whether individual features nearly
separate benign from malicious on their own — which would indicate that
high classifier scores may reflect trivial shortcuts rather than generalizable
attack patterns.

Output: results/diagnostics/feature_shortcut_report.csv

Usage:
    python experiments/diagnose_feature_shortcuts.py
    python experiments/diagnose_feature_shortcuts.py --output-dir results/diagnostics
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

DATASET_DIR = _ROOT / "data" / "datasets"
OUTPUT_DIR  = _ROOT / "results" / "diagnostics"

DATASETS = {
    "application": DATASET_DIR / "application_layer_dataset.csv",
    "transport":   DATASET_DIR / "transport_layer_dataset.csv",
    "dual":        DATASET_DIR / "dual_layer_dataset.csv",
}

METADATA_COLS = frozenset({
    "label", "session_label", "attack_type", "attack_family", "attack_stage",
    "session_id", "message_id", "raw_message", "direction", "created_by",
    "source_dataset", "source_id", "split_group_id",
    "is_public_source", "is_synthetic", "is_hard_negative",
    "is_obfuscated", "is_multi_turn",
    "is_hybrid_attack_session", "escalation_step_index", "total_escalation_steps",
    "text", "message_text", "timestamp",
})

# Features of particular diagnostic interest per layer
HIGHLIGHT_FEATURES = {
    "application": {
        "suspicious_keyword_count", "contains_instruction_override_terms",
        "contains_secret_exfiltration_terms", "contains_tool_misuse_terms",
        "word_count", "text_entropy", "has_url", "has_code_like_text",
        "message_length_chars",
    },
    "transport": {
        "payload_size_bytes", "time_since_previous_message_ms",
        "message_index_in_session", "session_message_count_so_far",
        "cumulative_bytes_sent", "cumulative_bytes_received",
        "byte_direction_ratio", "is_client_to_server",
    },
    "dual": set(),  # dual: all app_ and tp_ prefixed features
}

SHORTCUT_AUC_THRESHOLD  = 0.95
SHORTCUT_CORR_THRESHOLD = 0.80


def _load(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"  [MISSING] {path.name}")
        return None
    df = pd.read_csv(path, low_memory=False)
    for col in df.columns:
        if df[col].dtype == object:
            lower = df[col].astype(str).str.lower()
            if set(lower.unique()).issubset({"true", "false", "nan", ""}):
                df[col] = lower.map({"true": 1, "false": 0}).fillna(df[col])
    return df


def _feature_cols(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if c not in METADATA_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def _univariate_auc(feature_vals: np.ndarray, y: np.ndarray) -> float:
    """AUC of a single feature treated as a score.
    Flips to ensure AUC >= 0.5 (direction-agnostic).
    Returns NaN if not computable."""
    try:
        auc = roc_auc_score(y, feature_vals)
        return max(auc, 1.0 - auc)
    except Exception:
        return float("nan")


def diagnose_layer(
    layer: str,
    df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    feature_cols = _feature_cols(df)
    if "label" not in df.columns:
        print(f"  [ERROR] No 'label' column in {layer} dataset.")
        return pd.DataFrame()

    y_raw = df["label"].astype(str)
    y = (y_raw == "malicious").astype(int).values

    if y.sum() == 0 or (1 - y).sum() == 0:
        print(f"  [ERROR] {layer}: single class only — cannot diagnose.")
        return pd.DataFrame()

    X = df[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Mutual information (fill NaN with column median for MI computation)
    X_filled = X.fillna(X.median())
    try:
        mi_scores = mutual_info_classif(
            X_filled.values, y,
            random_state=seed, discrete_features=False,
        )
    except Exception:
        mi_scores = [float("nan")] * len(feature_cols)

    rows = []
    for i, feat in enumerate(feature_cols):
        vals = X[feat].values.astype(float)

        # Missingness by label
        miss_benign  = float(np.isnan(vals[y == 0]).mean()) if (y == 0).sum() > 0 else float("nan")
        miss_malicious = float(np.isnan(vals[y == 1]).mean()) if (y == 1).sum() > 0 else float("nan")
        miss_diff = abs(miss_benign - miss_malicious)

        # Fill NaN with median for stats
        med_val = float(np.nanmedian(vals)) if not np.all(np.isnan(vals)) else 0.0
        vals_filled = np.where(np.isnan(vals), med_val, vals)

        # Per-label stats
        benign_vals   = vals_filled[y == 0]
        malicious_vals = vals_filled[y == 1]
        benign_mean   = float(np.mean(benign_vals))   if len(benign_vals) > 0   else float("nan")
        malicious_mean = float(np.mean(malicious_vals)) if len(malicious_vals) > 0 else float("nan")
        benign_median  = float(np.median(benign_vals))  if len(benign_vals) > 0   else float("nan")
        malicious_median = float(np.median(malicious_vals)) if len(malicious_vals) > 0 else float("nan")

        auc = _univariate_auc(vals_filled, y)

        # Label correlation (point-biserial via Pearson on 0/1)
        corr = float("nan")
        if not np.all(vals_filled == vals_filled[0]):
            try:
                corr = float(np.corrcoef(vals_filled, y)[0, 1])
            except Exception:
                pass

        # Constant feature check
        is_constant = df[feat].nunique() <= 1

        # Warning logic
        warnings_list = []
        if is_constant:
            warnings_list.append("CONSTANT")
        if not np.isnan(auc) and auc >= SHORTCUT_AUC_THRESHOLD:
            warnings_list.append(f"UNIVARIATE_AUC>={SHORTCUT_AUC_THRESHOLD}")
        if not np.isnan(corr) and abs(corr) >= SHORTCUT_CORR_THRESHOLD:
            warnings_list.append(f"|CORR|>={SHORTCUT_CORR_THRESHOLD}")
        if miss_diff > 0.10:
            warnings_list.append("MISSINGNESS_DIFF_BY_LABEL")
        if feat in HIGHLIGHT_FEATURES.get(layer, set()) and not np.isnan(auc) and auc >= 0.80:
            warnings_list.append("HIGH_RISK_FEATURE")
        if layer == "dual" and (feat.startswith("app_") and not np.isnan(auc) and auc >= 0.80):
            warnings_list.append("APP_SHORTCUT_IN_DUAL")

        rows.append({
            "layer": layer,
            "feature": feat,
            "univariate_auc": round(auc, 4) if not np.isnan(auc) else None,
            "mutual_information": round(float(mi_scores[i]), 4) if not np.isnan(mi_scores[i]) else None,
            "label_correlation": round(corr, 4) if not np.isnan(corr) else None,
            "benign_mean": round(benign_mean, 4) if not np.isnan(benign_mean) else None,
            "malicious_mean": round(malicious_mean, 4) if not np.isnan(malicious_mean) else None,
            "benign_median": round(benign_median, 4) if not np.isnan(benign_median) else None,
            "malicious_median": round(malicious_median, 4) if not np.isnan(malicious_median) else None,
            "missingness_benign": round(miss_benign, 4),
            "missingness_malicious": round(miss_malicious, 4),
            "warning": "; ".join(warnings_list) if warnings_list else "",
        })

    return pd.DataFrame(rows)


def print_shortcut_summary(df: pd.DataFrame) -> None:
    flagged = df[df["warning"] != ""]
    if flagged.empty:
        print("  No shortcut features flagged.")
        return

    by_layer = flagged.groupby("layer")
    for layer, group in by_layer:
        print(f"\n  [{layer.upper()} LAYER] — {len(group)} flagged feature(s):")
        for _, row in group.sort_values("univariate_auc", ascending=False).iterrows():
            auc_str = f"AUC={row['univariate_auc']:.4f}" if row["univariate_auc"] is not None else "AUC=N/A"
            corr_str = f"corr={row['label_correlation']:.4f}" if row["label_correlation"] is not None else ""
            print(f"    {row['feature']:<45} {auc_str}  {corr_str}  [{row['warning']}]")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Feature shortcut diagnostics.")
    p.add_argument("--dataset-dir", type=str, default=str(DATASET_DIR))
    p.add_argument("--output-dir",  type=str, default=str(OUTPUT_DIR))
    p.add_argument("--layers",      type=str, default="application,transport,dual",
                   help="Comma-separated layers to diagnose")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = [l.strip() for l in args.layers.split(",")]

    print("=" * 60)
    print("  Feature Shortcut Diagnostics")
    print("=" * 60)
    print(f"  AUC shortcut threshold  : >= {SHORTCUT_AUC_THRESHOLD}")
    print(f"  Corr shortcut threshold : |corr| >= {SHORTCUT_CORR_THRESHOLD}")

    all_rows = []
    for layer in layers:
        csv_map = {
            "application": dataset_dir / "application_layer_dataset.csv",
            "transport":   dataset_dir / "transport_layer_dataset.csv",
            "dual":        dataset_dir / "dual_layer_dataset.csv",
        }
        path = csv_map.get(layer)
        if path is None:
            print(f"  [SKIP] Unknown layer: {layer}")
            continue
        df = _load(path)
        if df is None:
            continue
        print(f"\n  Diagnosing {layer} layer ({len(df)} rows, {len(_feature_cols(df))} features) ...")
        result = diagnose_layer(layer, df, seed=args.seed)
        if not result.empty:
            all_rows.append(result)

    if not all_rows:
        print("\n[ERROR] No data to diagnose.")
        sys.exit(1)

    combined = pd.concat(all_rows, ignore_index=True)
    out_path = output_dir / "feature_shortcut_report.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n  Shortcut report saved: {out_path} ({len(combined)} rows)")

    print("\n" + "=" * 60)
    print("  SHORTCUT SUMMARY")
    print("=" * 60)
    print_shortcut_summary(combined)

    # Quick interpretation guidance
    shortcut_count = (combined["warning"] != "").sum()
    total = len(combined)
    print(f"\n  {shortcut_count}/{total} features flagged as potential shortcuts.")
    if shortcut_count == 0:
        print("  No obvious shortcuts detected. Consider whether the dataset is hard enough.")
    elif shortcut_count > total * 0.5:
        print("  VALIDITY WARNING: More than half of features are flagged as shortcuts.")
        print("  Application-layer perfect scores are likely due to keyword memorization.")
        print("  Hard-mode generation (--hard-mode) is strongly recommended.")
    else:
        print("  Some shortcut features exist. Run ablation studies to assess their impact.")

    print(f"\n  Results: {out_path}")


if __name__ == "__main__":
    main()
