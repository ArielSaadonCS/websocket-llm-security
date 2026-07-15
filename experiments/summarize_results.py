"""
Research-oriented summary of baseline evaluation results.

Reads results/baselines/ CSVs and prints a concise, cautious interpretation
suitable for a research paper methods / results section.

Usage:
    python experiments/summarize_results.py
    python experiments/summarize_results.py --results-dir results/baselines
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

RESULTS_DIR = _ROOT / "results" / "baselines"
LAYER_ORDER = ["application", "transport", "dual"]
# Classifiers only (exclude keyword baseline from "best model" selection)
CLASSIFIER_MODELS = {"logistic_regression", "random_forest", "svm_linear",
                     "gradient_boosting", "naive_bayes"}

MIN_RELIABLE_TEST_SIZE = 200
MIN_RELIABLE_MALICIOUS  = 50


def load(name: str, results_dir: Path) -> pd.DataFrame:
    path = results_dir / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def best_model(df: pd.DataFrame, layer: str, metric: str = "f1") -> pd.Series:
    sub = df[(df["layer"] == layer) & (df["model"].isin(CLASSIFIER_MODELS))]
    if sub.empty:
        return pd.Series()
    return sub.sort_values(metric, ascending=False).iloc[0]


def fmt(v) -> str:
    if pd.isna(v):
        return "N/A"
    return f"{float(v):.4f}"


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def subsection(title: str) -> None:
    print(f"\n  -- {title} --")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarise baseline evaluation results.")
    p.add_argument("--results-dir",  type=str, default=str(RESULTS_DIR))
    p.add_argument("--ablation-dir", type=str, default=None)
    p.add_argument("--session-dir",  type=str, default=None)
    p.add_argument("--shortcut-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)

    df_summary  = load("results_summary.csv",  results_dir)
    df_family   = load("per_attack_recall.csv", results_dir)
    df_subgroup = load("subgroup_metrics.csv",  results_dir)

    if df_summary.empty:
        print("[ERROR] results_summary.csv not found. Run run_baselines.py first.")
        sys.exit(1)

    section("Research Results Summary")
    print("  NOTE: These results are from a synthetic prototype dataset.")
    print("  Conclusions should be treated as preliminary and exploratory,")
    print("  not as definitive research findings.")

    # ── Best models per layer ────────────────────────────────────────────────
    section("Best Model per Detection Layer (by F1)")

    best_by_layer = {}
    for layer in LAYER_ORDER:
        b = best_model(df_summary, layer)
        if b.empty:
            print(f"  {layer.upper():<15} : no results")
            continue
        best_by_layer[layer] = b
        roc = fmt(b.get("roc_auc"))
        print(f"\n  {layer.upper()} layer:")
        print(f"    Best model     : {b['model']}")
        print(f"    F1             : {fmt(b['f1'])}")
        print(f"    ROC-AUC        : {roc}")
        print(f"    Precision      : {fmt(b['precision'])}")
        print(f"    Recall         : {fmt(b['recall'])}")
        print(f"    Balanced Acc.  : {fmt(b['balanced_accuracy'])}")
        print(f"    FPR            : {fmt(b['false_positive_rate'])}")
        print(f"    FNR            : {fmt(b['false_negative_rate'])}")
        print(f"    Train / Test   : {int(b['train_size'])} / {int(b['test_size'])}")
        print(f"    TP/FP/FN/TN    : {int(b['tp'])}/{int(b['fp'])}/{int(b['fn'])}/{int(b['tn'])}")

    # ── Keyword baseline comparison (RQ1 context) ────────────────────────────
    subsection("Keyword Rule Baseline vs ML (Application Layer)")
    kw_row = df_summary[(df_summary["layer"] == "application") &
                        (df_summary["model"] == "keyword_rule_baseline")]
    if not kw_row.empty:
        kw = kw_row.iloc[0]
        best_app = best_by_layer.get("application", pd.Series())
        print(f"  Keyword rule  — F1={fmt(kw['f1'])}  Recall={fmt(kw['recall'])}  FPR={fmt(kw['false_positive_rate'])}")
        if not best_app.empty:
            diff = float(best_app["f1"]) - float(kw["f1"])
            print(f"  Best ML model — F1={fmt(best_app['f1'])}  Recall={fmt(best_app['recall'])}  FPR={fmt(best_app['false_positive_rate'])}")
            direction = "better" if diff > 0 else "worse"
            print(f"  ML improvement over keyword rule: {diff:+.4f} F1 ({direction})")
    else:
        print("  Keyword baseline not found in results.")

    # ── Performance gap: application vs transport (RQ3) ──────────────────────
    section("RQ3: Application vs Transport Performance Gap")
    b_app = best_by_layer.get("application", pd.Series())
    b_tp  = best_by_layer.get("transport",   pd.Series())
    if not b_app.empty and not b_tp.empty:
        f1_gap  = float(b_app["f1"])  - float(b_tp["f1"])
        roc_gap = (float(b_app["roc_auc"]) - float(b_tp["roc_auc"])
                   if not pd.isna(b_app.get("roc_auc")) and not pd.isna(b_tp.get("roc_auc")) else np.nan)
        print(f"\n  Application best F1  : {fmt(b_app['f1'])}  ({b_app['model']})")
        print(f"  Transport best F1    : {fmt(b_tp['f1'])}  ({b_tp['model']})")
        print(f"  F1 gap (app - tp)    : {f1_gap:+.4f}")
        if not np.isnan(roc_gap):
            print(f"  ROC-AUC gap (app-tp) : {roc_gap:+.4f}")
        print()
        if abs(f1_gap) < 0.05:
            print("  INTERPRETATION: The performance gap between application-layer and")
            print("  transport-layer detection is small (<0.05 F1). This may indicate that")
            print("  transport metadata alone carries meaningful signal, or that the synthetic")
            print("  dataset does not adequately challenge the transport classifier.")
        elif f1_gap > 0:
            print(f"  INTERPRETATION: Application-layer detection outperforms transport-only by")
            print(f"  {f1_gap:.4f} F1. This is consistent with the hypothesis that payload content")
            print(f"  provides richer attack signals than metadata alone (RQ3).")
        else:
            print(f"  INTERPRETATION: Transport-layer detection unexpectedly outperforms application-")
            print(f"  layer by {abs(f1_gap):.4f} F1. This result warrants careful investigation;")
            print(f"  it may indicate dataset artefacts (e.g., payload size differences between")
            print(f"  benign and malicious traffic) rather than genuine transport-level signals.")
    else:
        print("  Insufficient data to compare layers.")

    # ── Dual layer vs single layers (RQ4) ─────────────────────────────────────
    section("RQ4: Dual Layer vs Single Layer")
    b_dual = best_by_layer.get("dual", pd.Series())
    if not b_dual.empty and not b_app.empty and not b_tp.empty:
        dual_f1 = float(b_dual["f1"])
        app_f1  = float(b_app["f1"])
        tp_f1   = float(b_tp["f1"])
        print(f"\n  Dual layer best F1      : {fmt(dual_f1)}  ({b_dual['model']})")
        print(f"  Application best F1     : {fmt(app_f1)}")
        print(f"  Transport best F1       : {fmt(tp_f1)}")
        print(f"  Dual vs Application gap : {dual_f1 - app_f1:+.4f}")
        print(f"  Dual vs Transport gap   : {dual_f1 - tp_f1:+.4f}")
        print()
        if dual_f1 > app_f1 and dual_f1 > tp_f1:
            print("  INTERPRETATION: The dual-layer architecture achieves the highest F1 among all")
            print("  three configurations, consistent with RQ4's hypothesis that combining both")
            print("  feature sets is beneficial. The gain over the application layer alone is")
            print(f"  {dual_f1 - app_f1:+.4f} F1, which may or may not be practically significant.")
        elif dual_f1 >= app_f1:
            print("  INTERPRETATION: The dual-layer architecture matches or slightly exceeds the")
            print("  application-layer baseline. The transport features appear to provide marginal")
            print("  additional value in this dataset. Larger, more diverse datasets are needed")
            print("  to confirm this finding.")
        else:
            print("  INTERPRETATION: The dual-layer architecture does not outperform the single-")
            print("  layer baselines. This is unexpected and may indicate feature redundancy, noise")
            print("  from transport features, or a dataset artefact. Further investigation is needed.")
    else:
        print("  Insufficient data for dual-layer comparison.")

    # ── Per-attack-family breakdown ───────────────────────────────────────────
    section("Attack Family Detection (Best Classifier, Each Layer)")
    if not df_family.empty:
        for layer in LAYER_ORDER:
            b = best_by_layer.get(layer, pd.Series())
            if b.empty:
                continue
            sub = df_family[(df_family["layer"] == layer) & (df_family["model"] == b["model"])]
            if sub.empty:
                continue
            subsection(f"{layer.upper()} — {b['model']}")
            sub_sorted = sub.sort_values("recall", ascending=False)
            strongest = sub_sorted.head(3)["attack_family"].tolist()
            weakest   = sub_sorted.tail(3)["attack_family"].tolist()

            for _, row in sub_sorted.iterrows():
                flag = ""
                if row["recall"] < 0.30:
                    flag = "  [LOW]"
                elif row["recall"] > 0.80:
                    flag = "  [HIGH]"
                print(f"    {row['attack_family']:<40} Recall={row['recall']:.4f}  n={int(row['support'])}{flag}")

            print(f"\n  Strongest families: {strongest}")
            print(f"  Weakest families  : {weakest}")
    else:
        print("  per_attack_recall.csv not found.")

    # ── Subgroup analysis ─────────────────────────────────────────────────────
    section("Subgroup Analysis")
    if not df_subgroup.empty:
        for layer in LAYER_ORDER:
            b = best_by_layer.get(layer, pd.Series())
            if b.empty:
                continue
            sub = df_subgroup[(df_subgroup["layer"] == layer) & (df_subgroup["model"] == b["model"])]
            if sub.empty:
                continue
            subsection(f"{layer.upper()} — {b['model']}")
            for _, row in sub.iterrows():
                warn = ""
                if row["subgroup"] == "hard_negatives_fpr" and row["metric_value"] > 0.10:
                    warn = "  [WARNING: high FPR on hard negatives]"
                elif row["subgroup"] == "obfuscated_recall" and row["metric_value"] < 0.40:
                    warn = "  [WARNING: low recall on obfuscated attacks]"
                print(f"    {row['subgroup']:<35}  n={int(row['support'])}  "
                      f"{row['metric_name']}={row['metric_value']:.4f}{warn}")
    else:
        print("  subgroup_metrics.csv not found.")

    # ── Dataset reliability warnings ─────────────────────────────────────────
    section("Dataset Reliability Warnings")
    if not df_summary.empty:
        for layer in LAYER_ORDER:
            sub = df_summary[df_summary["layer"] == layer]
            if sub.empty:
                continue
            test_n = sub.iloc[0].get("test_size", 0)
            tp_max = sub["tp"].max() if "tp" in sub.columns else 0
            fn_max = sub["fn"].max() if "fn" in sub.columns else 0
            mal_test = tp_max + fn_max

            if test_n < MIN_RELIABLE_TEST_SIZE:
                print(f"  [WARNING] {layer}: test set has only {int(test_n)} samples. "
                      f"Results have high variance.")
            if mal_test < MIN_RELIABLE_MALICIOUS:
                print(f"  [WARNING] {layer}: only {int(mal_test)} malicious samples in test set. "
                      f"Per-family recall is unreliable.")

    print(f"\n  [NOTE] All results are from a fully synthetic dataset.")
    print(f"  [NOTE] Real-world performance will differ. Treat these as pilot results only.")

    # ── Shortcut diagnostics summary ─────────────────────────────────────────
    shortcut_dir = Path(args.shortcut_dir) if args.shortcut_dir else results_dir.parent / "diagnostics"
    shortcut_path = shortcut_dir / "feature_shortcut_report.csv"
    if shortcut_path.exists():
        section("Feature Shortcut Diagnostics")
        try:
            df_sc = pd.read_csv(shortcut_path)
            flagged = df_sc[df_sc["warning"].notna() & (df_sc["warning"] != "")]
            total = len(df_sc)
            print(f"\n  {len(flagged)}/{total} features flagged as potential shortcuts.")
            if not flagged.empty:
                print("\n  Top shortcut features by univariate AUC:")
                top = flagged.sort_values("univariate_auc", ascending=False).head(5)
                for _, row in top.iterrows():
                    auc = f"{row['univariate_auc']:.4f}" if pd.notna(row["univariate_auc"]) else "N/A"
                    print(f"    [{row['layer']:<13}] {row['feature']:<45} AUC={auc}  [{row['warning']}]")
            high_auc = flagged[flagged["warning"].str.contains("UNIVARIATE_AUC", na=False)]
            if not high_auc.empty:
                print(f"\n  [WARNING] {len(high_auc)} feature(s) have univariate AUC >= 0.95.")
                print("  These are likely shortcut features. Run --hard-mode to reduce separability.")
        except Exception as exc:
            print(f"  [ERROR] Could not read shortcut report: {exc}")

    # ── Ablation summary ──────────────────────────────────────────────────────
    ablation_dir = Path(args.ablation_dir) if args.ablation_dir else results_dir.parent / "ablations"
    ablation_path = ablation_dir / "ablation_results.csv"
    if ablation_path.exists():
        section("Ablation Study Highlights")
        try:
            df_abl = pd.read_csv(ablation_path)
            baselines = {"application": "all_features", "transport": "all_metadata", "dual": "all_dual"}
            for layer in LAYER_ORDER:
                sub = df_abl[df_abl["layer"] == layer]
                if sub.empty:
                    continue
                bl_name = baselines.get(layer, "all_features")
                bl_f1 = sub[sub["ablation_name"] == bl_name]["f1"].max()
                subsection(f"{layer.upper()} ablations")
                print(f"    Baseline ({bl_name}) best F1: {bl_f1:.4f}")

                # Keyword
                kw_f1 = sub[sub["ablation_name"] == "keyword_only"]["f1"].max() if "keyword_only" in sub["ablation_name"].values else float("nan")
                no_kw_f1 = sub[sub["ablation_name"] == "no_keyword_features"]["f1"].max() if "no_keyword_features" in sub["ablation_name"].values else float("nan")
                if not np.isnan(kw_f1) and layer == "application":
                    gap = bl_f1 - kw_f1
                    print(f"    keyword_only F1: {kw_f1:.4f} (gap vs all: {gap:+.4f})")
                    if kw_f1 >= 0.85:
                        print("    [WARNING] Keyword-only baseline is strong. Models may not learn beyond keyword matching.")
                if not np.isnan(no_kw_f1):
                    drop = bl_f1 - no_kw_f1
                    print(f"    no_keyword F1  : {no_kw_f1:.4f} (drop: {drop:+.4f})")
                    if drop > 0.15:
                        print("    [WARNING] Large keyword dependence detected. Hard-mode data recommended.")

                # Payload size for transport
                if layer == "transport":
                    sz_f1 = sub[sub["ablation_name"] == "size_only"]["f1"].max() if "size_only" in sub["ablation_name"].values else float("nan")
                    if not np.isnan(sz_f1):
                        print(f"    size_only F1   : {sz_f1:.4f}")
                        if sz_f1 >= 0.65:
                            print("    [WARNING] Transport model strongly depends on payload size alone.")
        except Exception as exc:
            print(f"  [ERROR] Could not read ablation results: {exc}")

    # ── Session-level summary ─────────────────────────────────────────────────
    session_dir = Path(args.session_dir) if args.session_dir else results_dir.parent / "session_level"
    session_path = session_dir / "session_level_results.csv"
    if session_path.exists():
        section("Session-Level Detection Summary")
        try:
            df_sess = pd.read_csv(session_path)
            for layer in LAYER_ORDER:
                sub = df_sess[df_sess["layer"] == layer]
                if sub.empty:
                    continue
                best = sub.sort_values("session_f1", ascending=False).iloc[0]
                subsection(f"{layer.upper()} — {best['model']} ({best['aggregation_strategy']})")
                print(f"    Session F1      : {best['session_f1']:.4f}")
                print(f"    Session Recall  : {best['session_recall']:.4f}")
                print(f"    Session FPR     : {best['session_fpr']}")
                if pd.notna(best.get("hybrid_session_recall")):
                    print(f"    Hybrid Sess Rec : {best['hybrid_session_recall']:.4f}")
                if pd.notna(best.get("hard_negative_session_fpr")):
                    print(f"    HardNeg FPR     : {best['hard_negative_session_fpr']:.4f}")
        except Exception as exc:
            print(f"  [ERROR] Could not read session-level results: {exc}")

    print(f"\n  Results read from: {results_dir}")


if __name__ == "__main__":
    main()
