"""
PCAP Transport Layer Experiment.

Trains classifiers on packet-level features extracted from simulated PCAP flows
and compares performance against the existing message-level transport layer.

Usage:
    python experiments/run_pcap_transport_experiment.py
    python experiments/run_pcap_transport_experiment.py --pcap-csv results/pcap/pcap_transport_features.csv
    python experiments/run_pcap_transport_experiment.py --pcap-csv results/pcap/pcap_transport_features.csv
                                                        --msg-transport-f1 0.8828
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_PCAP_CSV    = _ROOT / "results" / "pcap" / "pcap_transport_features.csv"
DEFAULT_OUTPUT_DIR  = _ROOT / "results" / "pcap_experiment"

# Baseline message-level transport F1 from Phase 7 medium experiment
MSG_TRANSPORT_F1    = 0.8828
MSG_TRANSPORT_ROC   = 0.9818

FEATURE_COLS = [
    "total_packets", "c2s_packets", "s2c_packets",
    "tcp_syn_count", "tcp_fin_count", "tcp_push_count",
    "c2s_bytes", "s2c_bytes", "total_bytes", "byte_ratio_c2s",
    "iat_mean_s", "iat_std_s", "iat_p25_s", "iat_p75_s", "iat_p95_s",
    "iat_min_s", "iat_max_s",
    "ack_delay_mean_s", "ack_delay_std_s",
    "packet_direction_flip_rate", "tcp_segments_estimated", "flow_duration_s",
]

CLASSIFIERS = {
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=4,
        subsample=0.8, random_state=42,
    ),
    "logistic_regression": LogisticRegression(
        C=1.0, max_iter=500, class_weight="balanced",
        solver="lbfgs", random_state=42,
    ),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _cv_score(clf, X, y, n_splits=5, seed=42):
    """Return (mean_f1, std_f1) via StratifiedKFold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[val_idx])
        scores.append(f1_score(y[val_idx], preds, zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def _train_eval(clf, X_tr, y_tr, X_te, y_te):
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else preds
    return {
        "f1":        round(f1_score(y_te, preds, zero_division=0), 4),
        "precision": round(precision_score(y_te, preds, zero_division=0), 4),
        "recall":    round(recall_score(y_te, preds, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_te, proba), 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pcap-csv", default=str(DEFAULT_PCAP_CSV),
                    help="Path to pcap_transport_features.csv")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--msg-transport-f1", type=float, default=MSG_TRANSPORT_F1)
    ap.add_argument("--msg-transport-roc", type=float, default=MSG_TRANSPORT_ROC)
    args = ap.parse_args()

    pcap_csv  = Path(args.pcap_csv)
    out_dir   = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  PCAP Transport Layer Experiment")
    print("=" * 62)

    if not pcap_csv.exists():
        print(f"[ERROR] CSV not found: {pcap_csv}")
        print("  Run generate_pcap_from_sessions.py first.")
        sys.exit(1)

    df = pd.read_csv(pcap_csv)
    print(f"\n[DATA]  Loaded {len(df)} sessions from {pcap_csv.name}")
    print(f"        Label distribution: {df['label'].value_counts().to_dict()}")
    print(f"        Attack families:    {df['attack_family'].nunique()} unique")

    # Feature matrix
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"[WARN]  Missing feature columns (will be skipped): {missing}")

    X = df[available].fillna(0).values.astype(np.float64)
    le = LabelEncoder()
    y  = le.fit_transform(df["label"])
    malicious_class = int(le.transform(["malicious"])[0]) if "malicious" in le.classes_ else 1

    # Ensure y=1 means malicious (for ROC)
    if malicious_class == 0:
        y = 1 - y

    print(f"        Feature columns:    {len(available)}")
    print(f"        Malicious label:    {int(y.sum())} / {len(y)} ({100*y.mean():.1f}%)")

    # Train/test split — deterministic stratified
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size,
        stratify=y, random_state=args.seed,
    )
    print(f"\n[SPLIT] Train={len(X_tr)}  Test={len(X_te)}")

    # ── Train all classifiers ─────────────────────────────────────────────────
    results = {}
    print("\n[TRAIN] Training classifiers ...\n")

    for name, clf in CLASSIFIERS.items():
        import copy, sklearn
        clf_instance = copy.deepcopy(clf)

        # Hold-out metrics
        metrics = _train_eval(clf_instance, X_tr, y_tr, X_te, y_te)

        # CV score
        cv_clf = copy.deepcopy(clf)
        cv_mean, cv_std = _cv_score(cv_clf, X, y, n_splits=args.cv_folds, seed=args.seed)

        metrics["cv_f1_mean"] = round(cv_mean, 4)
        metrics["cv_f1_std"]  = round(cv_std, 4)
        results[name] = metrics

        print(f"  {name:25s}  F1={metrics['f1']:.4f}  "
              f"Prec={metrics['precision']:.4f}  Rec={metrics['recall']:.4f}  "
              f"ROC={metrics['roc_auc']:.4f}  "
              f"CV={metrics['cv_f1_mean']:.3f}+/-{metrics['cv_f1_std']:.3f}")

    # Best by F1
    best_name = max(results, key=lambda k: results[k]["f1"])
    best = results[best_name]

    print(f"\n[BEST]  {best_name}")
    print(f"        F1={best['f1']:.4f}  Prec={best['precision']:.4f}  "
          f"Rec={best['recall']:.4f}  ROC={best['roc_auc']:.4f}")
    print(f"        CV: {best['cv_f1_mean']:.3f} +/- {best['cv_f1_std']:.3f}")

    # ── Comparison ────────────────────────────────────────────────────────────
    delta = best["f1"] - args.msg_transport_f1
    print(f"\n[CMP]   Message-level transport:  F1={args.msg_transport_f1:.4f}")
    direction_str = "+" if delta >= 0 else "-"
    print(f"        PCAP packet-level:         F1={best['f1']:.4f}  "
          f"({direction_str}{abs(delta):.4f})")

    # ── Feature importance ─────────────────────────────────────────────────────
    import copy
    best_clf = copy.deepcopy(CLASSIFIERS[best_name])
    best_clf.fit(X_tr, y_tr)

    if hasattr(best_clf, "feature_importances_"):
        importances = best_clf.feature_importances_
        feat_imp = sorted(zip(available, importances), key=lambda x: x[1], reverse=True)
        print("\n[FEAT]  Top feature importances (PCAP):")
        for feat, imp in feat_imp[:10]:
            print(f"        {feat:35s}  {imp:.4f}")
    else:
        feat_imp = []

    # ── Save results ─────────────────────────────────────────────────────────
    summary = {
        "best_classifier":        best_name,
        "pcap_f1":                best["f1"],
        "pcap_precision":         best["precision"],
        "pcap_recall":            best["recall"],
        "pcap_roc_auc":           best["roc_auc"],
        "pcap_cv_f1_mean":        best["cv_f1_mean"],
        "pcap_cv_f1_std":         best["cv_f1_std"],
        "msg_transport_f1":       args.msg_transport_f1,
        "msg_transport_roc":      args.msg_transport_roc,
        "f1_delta":               round(best["f1"] - args.msg_transport_f1, 4),
        "n_sessions":             int(len(df)),
        "n_features":             len(available),
        "all_classifiers":        results,
        "feature_importances":    {k: round(float(v), 4) for k, v in feat_imp},
    }

    json_path = out_dir / "pcap_experiment_summary.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[SAVE]  Summary -> {json_path}")

    # Results CSV
    rows = []
    for clf_name, m in results.items():
        rows.append({
            "layer": "transport_pcap",
            "classifier": clf_name,
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "roc_auc": m["roc_auc"],
            "cv_f1_mean": m["cv_f1_mean"],
            "cv_f1_std": m["cv_f1_std"],
        })
    csv_path = out_dir / "pcap_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[SAVE]  Results CSV -> {csv_path}")

    # ── Comparison plot ───────────────────────────────────────────────────────
    _make_comparison_plot(summary, out_dir)

    print("\n" + "=" * 62)
    print("  PCAP EXPERIMENT COMPLETE")
    print("=" * 62)
    print(f"  PCAP transport F1:        {best['f1']:.4f}")
    print(f"  Message-level transport:  {args.msg_transport_f1:.4f}")
    verdict = "PCAP is BETTER" if delta > 0.005 else ("similar" if abs(delta) <= 0.005 else "message-level is BETTER")
    print(f"  Verdict: {verdict}")
    print(f"  Output: {out_dir}")


def _make_comparison_plot(summary: dict, out_dir: Path):
    """Generate a bar chart comparing PCAP transport vs message-level transport."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[WARN]  matplotlib not available - skipping plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("PCAP Packet-Level vs Message-Level Transport Features", fontsize=13, y=1.02)

    # ── Left: F1 + ROC comparison bar chart ───────────────────────────────────
    ax = axes[0]
    metrics = ["F1", "ROC-AUC"]
    msg_vals  = [summary["msg_transport_f1"], summary["msg_transport_roc"]]
    pcap_vals = [summary["pcap_f1"], summary["pcap_roc_auc"]]

    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax.bar(x - width/2, msg_vals,  width, label="Message-Level",  color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width/2, pcap_vals, width, label="PCAP Packet-Level", color="#DD8452", alpha=0.85)

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_title("Transport Layer Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # ── Right: Per-classifier PCAP F1 ────────────────────────────────────────
    ax2 = axes[1]
    clf_names = list(summary["all_classifiers"].keys())
    clf_labels = [n.replace("_", "\n") for n in clf_names]
    clf_f1s = [summary["all_classifiers"][n]["f1"] for n in clf_names]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    bars3 = ax2.bar(clf_labels, clf_f1s, color=colors[:len(clf_names)], alpha=0.85)
    for bar in bars3:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8.5)

    # Baseline line
    ax2.axhline(summary["msg_transport_f1"], color="red", linestyle="--",
                linewidth=1.5, label=f"Msg-Level F1={summary['msg_transport_f1']:.4f}")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("F1 Score")
    ax2.set_title("PCAP Classifiers vs Baseline")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = out_dir / "pcap_transport_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT]  Comparison plot -> {plot_path}")


if __name__ == "__main__":
    main()
