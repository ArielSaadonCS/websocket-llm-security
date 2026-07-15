"""
Per-attack-family layer mapping evaluation.

Reads per-row prediction CSVs produced by run_baselines.py --save-predictions
and computes per-attack-family detection performance broken down by layer.

The goal is to empirically determine which attacks are detectable at which layer,
and compare the empirical result against the theoretical mapping in
docs/attack_layer_mapping.md.

Usage:
    # First run run_baselines.py with --save-predictions to generate prediction CSVs
    python experiments/run_baselines.py --save-predictions

    # Then run this script
    python experiments/evaluate_attack_layer_mapping.py
    python experiments/evaluate_attack_layer_mapping.py --predictions-dir results/baselines
    python experiments/evaluate_attack_layer_mapping.py --model gradient_boosting
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

# Theoretical layer assignments from docs/attack_layer_mapping.md
_THEORETICAL_LAYER = {
    "direct_prompt_injection":                    "content",
    "indirect_prompt_injection":                  "content",
    "jailbreak":                                  "content",
    "system_prompt_extraction":                   "content",
    "hidden_instruction_extraction":              "content",
    "data_exfiltration":                          "content",
    "rag_poisoning":                              "content",
    "tool_misuse":                                "content",
    "policy_bypass":                              "content",
    "obfuscated_injection":                       "content",
    "malformed_payload":                          "dual",
    "dos_flooding":                               "network",
    "message_burst":                              "network",
    "rate_limit_abuse":                           "network",
    "connection_abuse":                           "network",
    "payload_size_anomaly":                       "network",
    "repeated_probing":                           "dual",
    "slow_drain_exfiltration":                    "dual",
    "suspicious_reconnect_pattern":               "network",
    "hybrid_multi_turn_escalation":               "dual",
    "multi_turn_escalation":                      "dual",
    "repeated_probing_with_prompt_injection":     "dual",
    "tool_misuse_after_benign_context":           "dual",
    "data_exfiltration_after_reconnaissance":     "dual",
}

_LAYER_DISPLAY = {
    "application": "content",
    "transport":   "network",
    "dual":        "dual",
}


def load_predictions(predictions_dir: Path, model_name: str) -> Dict[str, pd.DataFrame]:
    """Load prediction CSVs for each layer for the specified model."""
    layers = {}
    for layer_key, layer_label in _LAYER_DISPLAY.items():
        fname = f"predictions_{layer_key}_{model_name}.csv"
        path = predictions_dir / fname
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            # Normalize boolean columns
            for col in df.columns:
                if df[col].dtype == object:
                    lower = df[col].astype(str).str.lower()
                    if set(lower.unique()).issubset({"true", "false", "nan", ""}):
                        df[col] = lower.map({"true": 1, "false": 0}).fillna(0)
            layers[layer_key] = df
        else:
            print(f"  [MISSING] {fname} — run run_baselines.py --save-predictions first")
    return layers


def compute_family_metrics(
    df: pd.DataFrame,
    family: str,
) -> Dict[str, Any]:
    """Compute recall, precision, and support for one attack family in one layer's predictions."""
    if "attack_family" not in df.columns:
        return {"support": 0, "recall": np.nan, "precision": np.nan, "fpr": np.nan}

    fam_mask = df["attack_family"].astype(str) == family
    support = int(fam_mask.sum())
    if support == 0:
        return {"support": 0, "recall": np.nan, "precision": np.nan, "fpr": np.nan}

    y_true = df.loc[fam_mask, "true_label"].values.astype(int)
    y_pred = df.loc[fam_mask, "predicted_label"].values.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan

    return {
        "support": support,
        "recall": round(float(recall), 4) if not np.isnan(recall) else np.nan,
        "precision": round(float(precision), 4) if not np.isnan(precision) else np.nan,
        "fpr": round(float(fpr), 4) if not np.isnan(fpr) else np.nan,
    }


def determine_empirical_layer(
    app_recall: float, tp_recall: float, dual_recall: float, threshold: float = 0.10
) -> str:
    """
    Classify attack as network/content/dual/unclear based on empirical recall differences.
    threshold: minimum recall difference to declare one layer 'better'.
    """
    vals = {
        "network": tp_recall if not np.isnan(tp_recall) else 0.0,
        "content": app_recall if not np.isnan(app_recall) else 0.0,
        "dual":    dual_recall if not np.isnan(dual_recall) else 0.0,
    }
    best_layer = max(vals, key=vals.get)
    best_val = vals[best_layer]
    second_val = sorted(vals.values(), reverse=True)[1]

    if best_val - second_val >= threshold:
        # One layer clearly best
        if best_layer == "network":
            return "network_detectable"
        elif best_layer == "content":
            return "content_required"
        else:
            return "dual_recommended"
    elif best_val < 0.30:
        return "unclear"
    else:
        # Close values — check if dual is top-2
        dual_v = vals["dual"]
        if dual_v >= best_val - threshold:
            return "dual_recommended"
        return "unclear"


def assess_theory_agreement(empirical: str, theoretical: str) -> str:
    """Compare empirical category with theoretical recommendation."""
    theory_map = {
        "network": "network_detectable",
        "content": "content_required",
        "dual": "dual_recommended",
    }
    expected = theory_map.get(theoretical, "unknown")
    if empirical == expected:
        return "true"
    elif empirical == "unclear":
        return "unclear"
    elif empirical == "dual_recommended" and theoretical in ("network", "content"):
        return "partial"
    elif expected == "dual_recommended" and empirical in ("network_detectable", "content_required"):
        return "partial"
    else:
        return "false"


def build_mapping_results(
    layers_data: Dict[str, pd.DataFrame],
    model_name: str,
) -> List[Dict[str, Any]]:
    """Build per-attack-family mapping results across all available layers."""
    # Collect all known attack families from prediction files
    all_families = set()
    for df in layers_data.values():
        if "attack_family" in df.columns:
            for f in df["attack_family"].dropna().unique():
                f = str(f)
                if f not in ("none", "", "nan"):
                    all_families.add(f)

    # Add theoretically known families
    all_families.update(_THEORETICAL_LAYER.keys())

    rows = []
    for family in sorted(all_families):
        app_metrics = compute_family_metrics(layers_data.get("application", pd.DataFrame()), family)
        tp_metrics  = compute_family_metrics(layers_data.get("transport", pd.DataFrame()), family)
        dual_metrics = compute_family_metrics(layers_data.get("dual", pd.DataFrame()), family)

        support = max(
            app_metrics["support"], tp_metrics["support"], dual_metrics["support"]
        )
        if support == 0:
            continue

        app_recall  = app_metrics["recall"]  if not np.isnan(app_metrics["recall"])  else 0.0
        tp_recall   = tp_metrics["recall"]   if not np.isnan(tp_metrics["recall"])   else 0.0
        dual_recall = dual_metrics["recall"] if not np.isnan(dual_metrics["recall"]) else 0.0

        best_layer = max(
            [("content", app_recall), ("network", tp_recall), ("dual", dual_recall)],
            key=lambda x: x[1]
        )[0]

        empirical_cat = determine_empirical_layer(app_recall, tp_recall, dual_recall)
        theoretical  = _THEORETICAL_LAYER.get(family, "unknown")
        agreement    = assess_theory_agreement(empirical_cat, theoretical)

        # Interpretation note
        if empirical_cat == "network_detectable" and theoretical == "content":
            note = "Empirically network-detectable despite theory predicting content — possible transport shortcut in synthetic data"
        elif empirical_cat == "content_required" and theoretical == "network":
            note = "Content layer outperforms theory expectation — review transport feature quality for this family"
        elif empirical_cat == "dual_recommended":
            note = "Both layers contribute; dual architecture recommended"
        elif empirical_cat == "unclear":
            note = "Low recall across all layers; attack family may be too subtle for current feature set"
        else:
            note = "Matches theoretical expectation"

        # Phase 6 Part C: confidence scoring
        recall_vals = sorted([app_recall, tp_recall, dual_recall], reverse=True)
        recall_margin = round(recall_vals[0] - recall_vals[1], 4) if len(recall_vals) >= 2 else 0.0

        if support >= 50:
            sample_count_confidence = "high"
        elif support >= 20:
            sample_count_confidence = "medium"
        else:
            sample_count_confidence = "low"

        if sample_count_confidence == "high" and recall_margin >= 0.10:
            mapping_confidence = "high"
        elif sample_count_confidence == "low" or recall_margin < 0.05:
            mapping_confidence = "low"
        else:
            mapping_confidence = "medium"

        # Final mapping decision: use empirical category translated to plain term
        _empirical_to_decision = {
            "network_detectable": "network",
            "content_required":   "content",
            "dual_recommended":   "dual",
            "unclear":            "unclear",
        }
        final_mapping_decision = _empirical_to_decision.get(empirical_cat, "unclear")

        # Caution note
        caution_parts: List[str] = []
        if sample_count_confidence == "low":
            caution_parts.append(f"low_support (n={support}): recall estimates unreliable")
        if sample_count_confidence == "medium":
            caution_parts.append(f"medium_support (n={support}): treat with caution")
        if recall_margin < 0.05 and empirical_cat != "unclear":
            caution_parts.append(
                f"narrow_margin ({recall_margin:.3f}): layers nearly equivalent — "
                "mapping may change with more data"
            )
        if mapping_confidence == "low" and agreement == "false":
            caution_parts.append(
                "theory_mismatch_low_confidence: empirical result disagrees with theory "
                "but confidence is low — collect more samples before concluding"
            )
        if empirical_cat == "network_detectable" and theoretical == "content":
            caution_parts.append(
                "transport_shortcut_suspected: run artifact audit "
                "(experiments/audit_attack_family_artifacts.py)"
            )
        caution_note = " | ".join(caution_parts) if caution_parts else ""

        rows.append({
            "attack_family":                    family,
            "model":                            model_name,
            "support":                          support,
            "application_recall":               round(app_recall, 4),
            "transport_recall":                 round(tp_recall, 4),
            "dual_recall":                      round(dual_recall, 4),
            "application_precision":            app_metrics["precision"],
            "transport_precision":              tp_metrics["precision"],
            "dual_precision":                   dual_metrics["precision"],
            "best_layer_by_recall":             best_layer,
            "recommended_layer_from_taxonomy":  theoretical,
            "empirical_layer_category":         empirical_cat,
            "agreement_with_taxonomy":          agreement,
            "interpretation_note":              note,
            "recall_margin":                    recall_margin,
            "sample_count_confidence":          sample_count_confidence,
            "mapping_confidence":               mapping_confidence,
            "final_mapping_decision":           final_mapping_decision,
            "caution_note":                     caution_note,
        })

    return rows


def build_coverage_summary(
    mapping_df: pd.DataFrame,
    model_name: str,
) -> List[Dict[str, Any]]:
    """Summary per detection layer: how many families it covers and average recall."""
    rows = []
    for layer_key, layer_label in [
        ("application", "content"),
        ("transport", "network"),
        ("dual", "dual"),
    ]:
        recall_col = f"{layer_key}_recall"
        if recall_col not in mapping_df.columns:
            continue

        recalls = mapping_df[recall_col].dropna()
        avg_recall = float(recalls.mean()) if len(recalls) > 0 else np.nan
        strong = mapping_df[mapping_df[recall_col] >= 0.75]["attack_family"].tolist()
        weak   = mapping_df[mapping_df[recall_col] < 0.40]["attack_family"].tolist()
        n_detected = int((mapping_df[recall_col] >= 0.50).sum())

        rows.append({
            "layer":                                    layer_label,
            "model":                                    model_name,
            "number_of_attack_families_detected":       n_detected,
            "average_recall_across_attack_families":    round(avg_recall, 4),
            "strong_attack_families":                   "; ".join(strong[:5]),
            "weak_attack_families":                     "; ".join(weak[:5]),
            "notes": (
                f"Total families with support: {len(mapping_df)}. "
                f"Strong (>=0.75 recall): {len(strong)}. "
                f"Weak (<0.40 recall): {len(weak)}."
            ),
        })
    return rows


def print_summary(mapping_df: pd.DataFrame) -> None:
    print(f"\n{'=' * 60}")
    print("  Attack-to-Layer Mapping Results")
    print("=" * 60)
    print(f"\n  {'Family':<40}  {'App':>6}  {'TP':>6}  {'Dual':>6}  Best       Agreement")
    print(f"  {'-' * 40}  {'-' * 6}  {'-' * 6}  {'-' * 6}  {'-' * 10}  ---------")
    for _, row in mapping_df.sort_values("attack_family").iterrows():
        app = f"{row['application_recall']:.3f}" if not pd.isna(row['application_recall']) else "  N/A"
        tp  = f"{row['transport_recall']:.3f}"   if not pd.isna(row['transport_recall'])   else "  N/A"
        dual= f"{row['dual_recall']:.3f}"        if not pd.isna(row['dual_recall'])        else "  N/A"
        best = row['best_layer_by_recall'][:8]
        agr  = row['agreement_with_taxonomy']
        flag = " [!]" if agr == "false" else ""
        print(f"  {row['attack_family']:<40}  {app:>6}  {tp:>6}  {dual:>6}  {best:<10}  {agr}{flag}")

    n_agree  = int((mapping_df["agreement_with_taxonomy"] == "true").sum())
    n_part   = int((mapping_df["agreement_with_taxonomy"] == "partial").sum())
    n_false  = int((mapping_df["agreement_with_taxonomy"] == "false").sum())
    n_unk    = int((mapping_df["agreement_with_taxonomy"] == "unclear").sum())
    total    = len(mapping_df)
    print(f"\n  Agreement: {n_agree}/{total} match theory  |  {n_part} partial  |  {n_false} disagree  |  {n_unk} unclear")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-attack-family layer mapping evaluation.")
    p.add_argument("--predictions-dir", type=str,
                   default=str(_ROOT / "results" / "baselines"),
                   help="Directory containing predictions_*.csv files")
    p.add_argument("--output-dir",      type=str,
                   default=str(_ROOT / "results" / "layer_mapping"),
                   help="Output directory")
    p.add_argument("--model",           type=str,
                   default="gradient_boosting",
                   help="Model name to evaluate (default: gradient_boosting)")
    p.add_argument("--all-models",      action="store_true",
                   help="Evaluate all available models")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.predictions_dir)
    out_dir  = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Attack-to-Layer Mapping Evaluation")
    print("=" * 60)
    print(f"  Predictions dir : {pred_dir}")
    print(f"  Output dir      : {out_dir}")

    # Discover available models
    if args.all_models:
        import re
        pattern = re.compile(r"^predictions_application_(.+)\.csv$")
        models = []
        for p in pred_dir.glob("predictions_application_*.csv"):
            m = pattern.match(p.name)
            if m:
                models.append(m.group(1))
        if not models:
            models = [args.model]
    else:
        models = [args.model]

    all_mapping: List[Dict] = []
    all_coverage: List[Dict] = []

    for model_name in models:
        print(f"\n  Model: {model_name}")
        layers_data = load_predictions(pred_dir, model_name)
        if not layers_data:
            print(f"  [SKIP] No prediction files found for model '{model_name}'")
            continue

        mapping_rows  = build_mapping_results(layers_data, model_name)
        coverage_rows = build_coverage_summary(pd.DataFrame(mapping_rows), model_name)
        all_mapping.extend(mapping_rows)
        all_coverage.extend(coverage_rows)

        if mapping_rows:
            print_summary(pd.DataFrame(mapping_rows))

    if not all_mapping:
        print("\n[ERROR] No results produced. Run run_baselines.py --save-predictions first.")
        sys.exit(1)

    # Save results
    df_map = pd.DataFrame(all_mapping)
    df_cov = pd.DataFrame(all_coverage)

    map_path = out_dir / "attack_layer_mapping_results.csv"
    cov_path = out_dir / "layer_coverage_summary.csv"

    df_map.to_csv(map_path, index=False)
    df_cov.to_csv(cov_path, index=False)

    print(f"\n  [OK] attack_layer_mapping_results.csv ({len(df_map)} rows)")
    print(f"  [OK] layer_coverage_summary.csv ({len(df_cov)} rows)")
    print(f"\n  Results: {out_dir}")


if __name__ == "__main__":
    main()
