"""
Public experiment table builder (Phase 5B, Part G).

Reads results from results/public_experiments/ and produces 4 output tables:

  1. public_source_summary.csv        — per-source sample counts and label distribution
  2. public_vs_synthetic_results.csv  — side-by-side F1/Precision/Recall for each condition
  3. generalization_results.csv       — train/test source breakdown for generalization conditions
  4. rq_public_dataset_interpretation.md — cautious textual interpretation of results

Saved to: results/public_experiments/tables/

Usage:
    python experiments/build_public_experiment_tables.py
    python experiments/build_public_experiment_tables.py --results-dir results/public_experiments/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import pandas as pd

RESULTS_DIR    = _ROOT / "results" / "public_experiments"
PUBLIC_SOURCES = _ROOT / "results" / "public_sources"
TABLES_DIR     = RESULTS_DIR / "tables"

_CONDITIONS = [
    "synthetic_only",
    "public_only",
    "hybrid_synthetic_public",
    "synthetic_to_public_generalization",
    "public_to_synthetic_generalization",
]

_LAYERS = ["application", "transport", "dual"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_baseline_results(condition_dir: Path) -> Dict[str, Optional[pd.DataFrame]]:
    """Load per-layer baseline results from results_summary.csv for a condition directory."""
    summary_path = condition_dir / "results_summary.csv"
    if not summary_path.exists():
        return {layer: None for layer in _LAYERS}
    try:
        df = pd.read_csv(summary_path)
    except Exception:
        return {layer: None for layer in _LAYERS}

    dfs: Dict[str, Optional[pd.DataFrame]] = {}
    for layer in _LAYERS:
        sub = df[df["layer"] == layer].copy() if "layer" in df.columns else pd.DataFrame()
        dfs[layer] = sub if not sub.empty else None
    return dfs


def _best_row(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extract best-model row from a layer results DataFrame."""
    if df is None or df.empty:
        return {"model": "N/A", "f1": None, "precision": None, "recall": None, "support": None}
    # skip baseline row if present
    if "model" in df.columns:
        df = df[df["model"] != "keyword_rule_baseline"].copy()
    if df.empty:
        return {"model": "N/A", "f1": None, "precision": None, "recall": None, "support": None}

    for col in ["f1", "f1_score", "test_f1", "macro_f1"]:
        if col in df.columns:
            best_idx = df[col].idxmax()
            row = df.loc[best_idx]
            model_name = str(row.get("model", row.get("model_name", "unknown")))
            f1_val     = round(float(row[col]), 4) if pd.notna(row[col]) else None
            prec_val   = None
            rec_val    = None
            for pc in ["precision", "precision_score"]:
                if pc in row.index and pd.notna(row[pc]):
                    prec_val = round(float(row[pc]), 4)
                    break
            for rc in ["recall", "recall_score"]:
                if rc in row.index and pd.notna(row[rc]):
                    rec_val = round(float(row[rc]), 4)
                    break
            support = int(row["test_size"]) if "test_size" in row.index and pd.notna(row.get("test_size")) else None
            return {"model": model_name, "f1": f1_val, "precision": prec_val,
                    "recall": rec_val, "support": support}
    return {"model": "N/A", "f1": None, "precision": None, "recall": None, "support": None}


# ---------------------------------------------------------------------------
# Table 1: public_source_summary.csv
# ---------------------------------------------------------------------------

def build_source_summary() -> pd.DataFrame:
    """Per-source sample counts from normalized_public_samples.csv."""
    csv_path = PUBLIC_SOURCES / "normalized_public_samples.csv"
    if not csv_path.exists():
        print(f"  [INFO] {csv_path.name} not found — source summary will be empty.")
        return pd.DataFrame(columns=[
            "source_dataset", "source_file", "total_samples",
            "benign_samples", "malicious_samples", "unknown_samples",
            "usable_samples", "citation_placeholder",
        ])

    df = pd.read_csv(csv_path)
    rows: List[Dict[str, Any]] = []
    for src, grp in df.groupby("source_dataset"):
        b = int((grp["normalized_label"] == "benign").sum())
        m = int((grp["normalized_label"] == "malicious").sum())
        u = int((grp["normalized_label"] == "unknown").sum())
        sf = str(grp["source_file"].iloc[0]) if "source_file" in grp.columns else ""
        cite = str(grp["citation_placeholder"].iloc[0]) if "citation_placeholder" in grp.columns else ""
        rows.append({
            "source_dataset":       src,
            "source_file":          sf,
            "total_samples":        len(grp),
            "benign_samples":       b,
            "malicious_samples":    m,
            "unknown_samples":      u,
            "usable_samples":       b + m,
            "citation_placeholder": cite[:120] if cite else "",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 2: public_vs_synthetic_results.csv
# ---------------------------------------------------------------------------

def build_comparison_table(results_dir: Path) -> pd.DataFrame:
    """Side-by-side F1/Precision/Recall per condition and layer."""
    rows: List[Dict[str, Any]] = []
    for cond in _CONDITIONS:
        cond_dir = results_dir / cond
        if not cond_dir.exists():
            # Condition was not run — still include a placeholder row
            for layer in _LAYERS:
                rows.append({
                    "condition": cond,
                    "layer":     layer,
                    "model":     "not_run",
                    "f1":        None,
                    "precision": None,
                    "recall":    None,
                    "support":   None,
                    "notes":     "condition directory not found",
                })
            continue

        layer_dfs = _load_baseline_results(cond_dir)
        for layer in _LAYERS:
            best = _best_row(layer_dfs.get(layer))
            rows.append({
                "condition": cond,
                "layer":     layer,
                "model":     best["model"],
                "f1":        best["f1"],
                "precision": best["precision"],
                "recall":    best["recall"],
                "support":   best["support"],
                "notes":     "",
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 3: generalization_results.csv
# ---------------------------------------------------------------------------

def build_generalization_table(results_dir: Path) -> pd.DataFrame:
    """Train/test source breakdown for generalization conditions."""
    gen_conditions = [
        "synthetic_to_public_generalization",
        "public_to_synthetic_generalization",
    ]
    rows: List[Dict[str, Any]] = []
    for cond in gen_conditions:
        cond_dir = results_dir / cond
        train_source = "synthetic" if "synthetic_to" in cond else "public"
        test_source  = "public"    if "synthetic_to" in cond else "synthetic"

        if not cond_dir.exists():
            for layer in _LAYERS:
                rows.append({
                    "condition":      cond,
                    "train_source":   train_source,
                    "test_source":    test_source,
                    "layer":          layer,
                    "model":          "N/A",
                    "f1":             None,
                    "precision":      None,
                    "recall":         None,
                    "interpretation": "not_run",
                })
            continue

        layer_dfs = _load_baseline_results(cond_dir)
        for layer in _LAYERS:
            best = _best_row(layer_dfs.get(layer))
            f1 = best["f1"]
            if f1 is None:
                interp = "no_data"
            elif f1 >= 0.85:
                interp = "strong_generalization"
            elif f1 >= 0.70:
                interp = "moderate_generalization"
            elif f1 >= 0.55:
                interp = "weak_generalization"
            else:
                interp = "poor_generalization"

            rows.append({
                "condition":      cond,
                "train_source":   train_source,
                "test_source":    test_source,
                "layer":          layer,
                "model":          best["model"],
                "f1":             f1,
                "precision":      best["precision"],
                "recall":         best["recall"],
                "interpretation": interp,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 4: rq_public_dataset_interpretation.md
# ---------------------------------------------------------------------------

_INTERP_THRESHOLDS = {
    "strong_generalization":   (0.85, "Patterns learned in one domain transferred well to the other."),
    "moderate_generalization": (0.70, "Some patterns transferred; domain shift reduced performance."),
    "weak_generalization":     (0.55, "Limited transfer; domain-specific features likely dominant."),
    "poor_generalization":     (0.0,  "Minimal transfer; the two distributions are highly dissimilar."),
}


def _describe_f1_delta(synthetic_f1: Optional[float], public_f1: Optional[float]) -> str:
    if synthetic_f1 is None or public_f1 is None:
        return "Comparison unavailable — one or both conditions did not produce results."
    delta = public_f1 - synthetic_f1
    if abs(delta) < 0.03:
        return f"Performance is comparable (delta={delta:+.3f}), suggesting no strong distribution shift."
    elif delta > 0:
        return (f"Public-trained model outperforms synthetic by {delta:.3f}. "
                "This may indicate that public samples provide richer or more diverse signals.")
    else:
        return (f"Synthetic-trained model outperforms public by {abs(delta):.3f}. "
                "This may indicate that public samples cover a narrower range of attack patterns.")


def build_interpretation_report(
    comparison_df: pd.DataFrame,
    generalization_df: pd.DataFrame,
) -> str:
    lines = [
        "# RQ: Public Dataset Integration — Interpretation Notes",
        "",
        "> **Caution:** All findings below are specific to this dataset, these classifiers,",
        "> and this evaluation setup. They should not be generalized beyond the scope of",
        "> this research prototype. Domain shift, sample size differences, and synthetic",
        "> dataset construction choices all affect the comparisons.",
        "",
        "---",
        "",
        "## 1. Synthetic vs. Public Performance (RQ1 / RQ3)",
        "",
    ]

    # Compare synthetic_only vs public_only for application layer
    def _get_f1(cond: str, layer: str) -> Optional[float]:
        if comparison_df.empty:
            return None
        mask = (comparison_df["condition"] == cond) & (comparison_df["layer"] == layer)
        sub = comparison_df[mask]
        if sub.empty:
            return None
        v = sub["f1"].iloc[0]
        return float(v) if pd.notna(v) else None

    synth_app = _get_f1("synthetic_only", "application")
    pub_app   = _get_f1("public_only", "application")
    hybrid_app = _get_f1("hybrid_synthetic_public", "application")

    lines += [
        f"**Application layer — synthetic_only F1:** "
        f"{synth_app:.4f}" if synth_app is not None else "**Application layer — synthetic_only F1:** N/A",
        f"**Application layer — public_only F1:** "
        f"{pub_app:.4f}" if pub_app is not None else "**Application layer — public_only F1:** N/A",
        f"**Application layer — hybrid F1:** "
        f"{hybrid_app:.4f}" if hybrid_app is not None else "**Application layer — hybrid F1:** N/A",
        "",
        _describe_f1_delta(synth_app, pub_app),
        "",
        "> Note: if public_only F1 is lower, this may partly reflect class imbalance",
        "> in the available public datasets (e.g., attack-only sources with no benign samples).",
        "",
    ]

    lines += [
        "## 2. Generalization Results",
        "",
    ]

    if generalization_df.empty or generalization_df["f1"].isna().all():
        lines += [
            "Generalization conditions were not run or produced no results.",
            "",
        ]
    else:
        for _, row in generalization_df.iterrows():
            if row["layer"] != "application":
                continue
            cond  = row["condition"]
            f1    = row["f1"]
            interp = row.get("interpretation", "no_data")
            f1_str = f"{f1:.4f}" if pd.notna(f1) and f1 is not None else "N/A"
            desc_key = interp if interp in _INTERP_THRESHOLDS else "poor_generalization"
            _, desc = _INTERP_THRESHOLDS.get(desc_key, (0, "Interpretation unavailable."))
            lines += [
                f"**{cond}** (application layer F1 = {f1_str})",
                f"  - Interpretation: *{interp}*",
                f"  - {desc}",
                "",
            ]

    lines += [
        "## 3. Transport Layer (RQ2)",
        "",
        "Transport-layer models are trained on metadata features only, not text content.",
        "Public samples receive simulated transport metadata (via `build_session_from_public_sample()`).",
        "Their transport metadata should not trivially separate them from synthetic sessions.",
        "",
        "> If transport-layer F1 for public_only is substantially higher than for synthetic_only,",
        "> this may indicate that the simulated metadata for public samples carries",
        "> inadvertent distributional artifacts. Inspect the transport feature distributions",
        "> before drawing conclusions.",
        "",
        "## 4. Limitations and Caveats",
        "",
        "- **Synthetic metadata for public samples:** Public text samples are wrapped in",
        "  synthetic transport metadata generated by `SessionMetadataTracker`. This metadata",
        "  does not reflect real WebSocket traffic patterns from the original dataset source.",
        "",
        "- **Single-message sessions:** In `single_turn_public` mode, each public sample",
        "  becomes a one-turn session. Real sessions typically contain multiple messages.",
        "  The `context_wrapped_public` and `hybrid_public_escalation` modes partially",
        "  address this but introduce synthetic warm-up messages.",
        "",
        "- **Class imbalance in public sources:** Some public sources are attack-only.",
        "  When running `public_only`, the benign class relies on whatever benign samples",
        "  are available in the loaded datasets. If no benign samples exist, results",
        "  for `public_only` are not meaningful for real deployment.",
        "",
        "- **No claim of universal generalization:** These results describe behavior",
        "  within this experimental setup. Real-world generalization depends on",
        "  deployment context, adversary behavior, and system configuration.",
        "",
        "---",
        "",
        "*Generated by `experiments/build_public_experiment_tables.py`*",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5B: Build public experiment summary tables."
    )
    p.add_argument("--results-dir", type=str, default=str(RESULTS_DIR),
                   help="Path to results/public_experiments/ (default: auto)")
    p.add_argument("--output-dir", type=str, default=str(TABLES_DIR),
                   help="Where to save output tables (default: results/public_experiments/tables/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Phase 5B: Public Experiment Table Builder")
    print("=" * 60)
    print(f"  Results dir : {results_dir}")
    print(f"  Output dir  : {out_dir}")
    print()

    # Table 1: source summary
    source_summary = build_source_summary()
    t1_path = out_dir / "public_source_summary.csv"
    source_summary.to_csv(t1_path, index=False)
    print(f"  [OK] {t1_path.name}  ({len(source_summary)} rows)")

    # Table 2: comparison results
    comparison = build_comparison_table(results_dir)
    t2_path = out_dir / "public_vs_synthetic_results.csv"
    comparison.to_csv(t2_path, index=False)
    print(f"  [OK] {t2_path.name}  ({len(comparison)} rows)")

    # Table 3: generalization results
    generalization = build_generalization_table(results_dir)
    t3_path = out_dir / "generalization_results.csv"
    generalization.to_csv(t3_path, index=False)
    print(f"  [OK] {t3_path.name}  ({len(generalization)} rows)")

    # Table 4: interpretation report
    report_text = build_interpretation_report(comparison, generalization)
    t4_path = out_dir / "rq_public_dataset_interpretation.md"
    t4_path.write_text(report_text, encoding="utf-8")
    print(f"  [OK] {t4_path.name}")

    print()
    print("  Summary:")
    if not source_summary.empty:
        total_usable = source_summary["usable_samples"].sum()
        print(f"    Public sources    : {len(source_summary)}")
        print(f"    Total usable      : {total_usable}")

    conditions_with_data = [
        c for c in _CONDITIONS
        if (results_dir / c).exists()
    ]
    print(f"    Conditions found  : {len(conditions_with_data)} / {len(_CONDITIONS)}")
    if conditions_with_data:
        for c in conditions_with_data:
            print(f"      [found] {c}")
    missing = [c for c in _CONDITIONS if c not in conditions_with_data]
    for c in missing:
        print(f"      [miss]  {c}")

    print(f"\n  Tables saved to: {out_dir}")
    print(f"  Interpretation : {t4_path.name}")
    print(f"\n  CAUTION: Interpret results cautiously.")
    print(f"           See {t4_path.name} for limitations and caveats.")


if __name__ == "__main__":
    main()
