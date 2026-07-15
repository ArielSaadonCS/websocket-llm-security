"""
Triple Fusion Experiment: Application + Transport + PCAP (56 features).

Joins the per-message dual-layer dataset (34 App+Transport features) with
the per-session PCAP dataset (22 packet-level features) on session_id,
then trains classifiers on all 56 combined features.

Compares 5 detection layers:
  App only    (9 features)
  Transport   (25 features)
  PCAP        (22 features, session-level)
  Dual        (34 = App + Transport)
  Triple      (56 = App + Transport + PCAP)  ← new

Usage:
    python experiments/run_triple_fusion_experiment.py
    python experiments/run_triple_fusion_experiment.py --cv-folds 3 --test-size 0.2
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

# ── Paths ─────────────────────────────────────────────────────────────────────

DUAL_CSV = (
    _ROOT / "data" / "datasets" / "final"
    / "hybrid_synthetic_public" / "dual_layer_dataset.csv"
)
PCAP_CSV = _ROOT / "results" / "pcap" / "pcap_transport_features.csv"
OUT_DIR  = _ROOT / "results" / "triple_fusion"

# ── Feature column definitions ────────────────────────────────────────────────

APP_COLS = [
    "app_message_length_chars", "app_word_count",
    "app_contains_instruction_override_terms",
    "app_contains_secret_exfiltration_terms",
    "app_contains_tool_misuse_terms",
    "app_suspicious_keyword_count",
    "app_has_url", "app_has_code_like_text", "app_text_entropy",
]

TRANSPORT_COLS = [
    "tp_payload_size_bytes", "tp_is_client_to_server",
    "tp_message_index_in_session", "tp_time_since_previous_message_ms",
    "tp_time_since_prev_sec", "tp_session_message_count_so_far",
    "tp_cumulative_bytes_sent", "tp_cumulative_bytes_received",
    "tp_total_bytes_in_session", "tp_byte_direction_ratio",
    "tp_session_duration_ms", "tp_messages_per_second",
    "tp_rolling_message_rate", "tp_burst_score",
    "tp_reconnect_count", "tp_connection_sequence_id",
    "tp_time_since_previous_connection_ms",
    "tp_max_payload_size_in_session", "tp_mean_payload_size_in_session",
    "tp_payload_size_zscore", "tp_direction_flip_rate",
    "tp_client_to_server_ratio", "tp_server_to_client_ratio",
    "tp_idle_gap_max_ms", "tp_idle_gap_mean_ms",
]

PCAP_FEATURE_COLS = [
    "total_packets", "c2s_packets", "s2c_packets",
    "tcp_syn_count", "tcp_fin_count", "tcp_push_count",
    "c2s_bytes", "s2c_bytes", "total_bytes", "byte_ratio_c2s",
    "iat_mean_s", "iat_std_s", "iat_p25_s", "iat_p75_s", "iat_p95_s",
    "iat_min_s", "iat_max_s",
    "ack_delay_mean_s", "ack_delay_std_s",
    "packet_direction_flip_rate", "tcp_segments_estimated", "flow_duration_s",
]
# Prefixed names after merge (to avoid any future naming collision)
PCAP_COLS_MERGED = [f"pcap_{c}" for c in PCAP_FEATURE_COLS]

DUAL_COLS   = APP_COLS + TRANSPORT_COLS          # 34
TRIPLE_COLS = APP_COLS + TRANSPORT_COLS + PCAP_COLS_MERGED  # 56

LAYER_FEATURE_SETS = {
    "app":       APP_COLS,
    "transport": TRANSPORT_COLS,
    "pcap":      PCAP_COLS_MERGED,
    "dual":      DUAL_COLS,
    "triple":    TRIPLE_COLS,
}

# ── Classifiers ───────────────────────────────────────────────────────────────

CLASSIFIERS = {
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=6,
        min_samples_leaf=20, random_state=42,
        class_weight="balanced",
    ),
    "logistic_regression": LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced",
        solver="lbfgs", random_state=42,
    ),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _cv_score(clf, X, y, n_splits, seed):
    if n_splits < 2:
        return float("nan"), float("nan")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        preds = copy.deepcopy(clf).fit(X[tr], y[tr]).predict(X[va])
        scores.append(f1_score(y[va], preds, zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def _train_eval(clf, X_tr, y_tr, X_te, y_te):
    clf = copy.deepcopy(clf)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else preds
    return {
        "f1":        round(float(f1_score(y_te, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_te, preds, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_te, proba)), 4),
    }, clf


def _best_result(results):
    return max(results, key=lambda k: results[k]["f1"])


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dual-csv",  default=str(DUAL_CSV))
    ap.add_argument("--pcap-csv",  default=str(PCAP_CSV))
    ap.add_argument("--output-dir", default=str(OUT_DIR))
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--cv-folds",  type=int, default=3,
                    help="Stratified K-fold CV folds (0 = skip CV)")
    ap.add_argument("--seed",      type=int, default=42)
    args = ap.parse_args()

    dual_path = Path(args.dual_csv)
    pcap_path = Path(args.pcap_csv)
    out_dir   = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("  TRIPLE FUSION EXPERIMENT  (App + Transport + PCAP = 56 features)")
    print("=" * 68)

    # ── Load data ─────────────────────────────────────────────────────────────
    if not dual_path.exists():
        print(f"[ERROR] Dual-layer CSV not found: {dual_path}")
        sys.exit(1)
    if not pcap_path.exists():
        print(f"[ERROR] PCAP CSV not found: {pcap_path}")
        print("  Run: python experiments/generate_pcap_from_sessions.py "
              "--input data/logs/final/hybrid_sessions.jsonl "
              "--output-dir results/pcap --features-only")
        sys.exit(1)

    print(f"\n[LOAD] Reading dual-layer dataset …")
    dual = pd.read_csv(dual_path)
    print(f"       {len(dual):,} message rows,  {dual['session_id'].nunique():,} sessions")

    print(f"[LOAD] Reading PCAP features …")
    pcap = pd.read_csv(pcap_path)
    print(f"       {len(pcap):,} sessions,  {len(PCAP_FEATURE_COLS)} features")

    # Prefix PCAP feature columns before merge
    rename_map = {c: f"pcap_{c}" for c in PCAP_FEATURE_COLS}
    pcap_renamed = pcap.rename(columns=rename_map)[["session_id"] + PCAP_COLS_MERGED]

    # Merge: each message row gains the PCAP features of its session
    merged = dual.merge(pcap_renamed, on="session_id", how="inner")
    print(f"\n[JOIN] After inner join on session_id: {len(merged):,} message rows "
          f"({merged['session_id'].nunique():,} sessions)")

    # Encode label (benign=0, malicious=1)
    le = LabelEncoder()
    y_all = le.fit_transform(merged["label"])
    if "malicious" in le.classes_ and le.transform(["malicious"])[0] == 0:
        y_all = 1 - y_all

    malicious_count = int(y_all.sum())
    print(f"       Malicious: {malicious_count:,} / {len(y_all):,} "
          f"({100*y_all.mean():.1f}%)")

    # Stratified train/test split on the full merged set
    idx = np.arange(len(merged))
    tr_idx, te_idx = train_test_split(
        idx, test_size=args.test_size, stratify=y_all, random_state=args.seed,
    )
    print(f"\n[SPLIT] Train={len(tr_idx):,}  Test={len(te_idx):,}")

    # ── Train all layers × all classifiers ────────────────────────────────────
    print("\n[TRAIN] Running all 5 layer configurations ...\n")

    layer_best = {}     # layer_name -> best metrics
    layer_all  = {}     # layer_name -> {clf_name: metrics}
    best_triple_clf = None

    for layer_name, feat_cols in LAYER_FEATURE_SETS.items():
        available = [c for c in feat_cols if c in merged.columns]
        missing   = [c for c in feat_cols if c not in merged.columns]
        if missing:
            print(f"  [WARN] {layer_name}: missing columns skipped: {missing[:5]}...")

        X_all = merged[available].fillna(0).values.astype(np.float64)
        X_tr  = X_all[tr_idx]
        X_te  = X_all[te_idx]
        y_tr  = y_all[tr_idx]
        y_te  = y_all[te_idx]

        clf_results = {}
        for clf_name, clf in CLASSIFIERS.items():
            metrics, trained_clf = _train_eval(clf, X_tr, y_tr, X_te, y_te)
            cv_mean, cv_std = _cv_score(clf, X_all, y_all, args.cv_folds, args.seed)
            cv_str = (f"{cv_mean:.3f}±{cv_std:.3f}" if not np.isnan(cv_mean) else "n/a")
            metrics["cv_f1_mean"] = round(cv_mean, 4) if not np.isnan(cv_mean) else None
            metrics["cv_f1_std"]  = round(cv_std, 4) if not np.isnan(cv_std) else None
            clf_results[clf_name] = metrics

            if layer_name == "triple":
                best_triple_name = _best_result(clf_results)
                if clf_name == best_triple_name:
                    best_triple_clf = (trained_clf, available)

        best_name = _best_result(clf_results)
        layer_best[layer_name] = {"name": best_name, **clf_results[best_name]}
        layer_all[layer_name]  = clf_results

        best_m = clf_results[best_name]
        cv_str = (f"{best_m['cv_f1_mean']:.3f}±{best_m['cv_f1_std']:.3f}"
                  if best_m.get("cv_f1_mean") is not None else "no-cv")
        print(f"  [{layer_name:10s}] best={best_name}  "
              f"F1={best_m['f1']:.4f}  "
              f"Prec={best_m['precision']:.4f}  "
              f"Rec={best_m['recall']:.4f}  "
              f"ROC={best_m['roc_auc']:.4f}  "
              f"CV={cv_str}  "
              f"({len(available)} feats)")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  LAYER COMPARISON SUMMARY")
    print("=" * 68)
    print(f"  {'Layer':<12} {'#Feats':>6}  {'F1':>7}  {'Prec':>7}  {'Rec':>7}  "
          f"{'ROC':>7}  {'Best Clf'}")
    print("  " + "-" * 66)

    n_feats_map = {
        "app": len(APP_COLS),
        "transport": len(TRANSPORT_COLS),
        "pcap": len(PCAP_COLS_MERGED),
        "dual": len(DUAL_COLS),
        "triple": len(TRIPLE_COLS),
    }
    for layer_name in ["app", "transport", "pcap", "dual", "triple"]:
        m = layer_best[layer_name]
        nf = n_feats_map[layer_name]
        print(f"  {layer_name:<12} {nf:>6}  {m['f1']:>7.4f}  "
              f"{m['precision']:>7.4f}  {m['recall']:>7.4f}  "
              f"{m['roc_auc']:>7.4f}  {m['name']}")

    # Delta: Triple vs Dual
    triple_f1 = layer_best["triple"]["f1"]
    dual_f1   = layer_best["dual"]["f1"]
    delta     = round(triple_f1 - dual_f1, 4)
    direction = "+" if delta >= 0 else ""
    print(f"\n  Triple vs Dual:  {direction}{delta:+.4f} F1  "
          f"({'+' if delta >= 0 else ''}{delta*100:.2f} pp)")

    # ── Feature importance for Triple RF ─────────────────────────────────────
    if best_triple_clf is not None:
        clf_obj, feat_names = best_triple_clf
        if hasattr(clf_obj, "feature_importances_"):
            importances = clf_obj.feature_importances_
            sorted_feats = sorted(
                zip(feat_names, importances), key=lambda x: x[1], reverse=True
            )
            print("\n  Top-15 feature importances (Triple Fusion):")
            for feat, imp in sorted_feats[:15]:
                layer_tag = (
                    "APP" if feat.startswith("app_") else
                    "PCAP" if feat.startswith("pcap_") else "TP"
                )
                print(f"    [{layer_tag:4s}] {feat:<45s}  {imp:.4f}")
        else:
            sorted_feats = []
    else:
        sorted_feats = []

    # ── Save results ──────────────────────────────────────────────────────────
    summary = {
        "n_messages_total":  int(len(merged)),
        "n_sessions_total":  int(merged["session_id"].nunique()),
        "train_size":        int(len(tr_idx)),
        "test_size":         int(len(te_idx)),
        "n_features": n_feats_map,
        "layer_best": layer_best,
        "layer_all":  layer_all,
        "triple_vs_dual_f1_delta": delta,
        "feature_importances_triple": {
            k: round(float(v), 4) for k, v in sorted_feats[:20]
        },
    }
    json_path = out_dir / "triple_fusion_summary.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[SAVE] Summary ->{json_path}")

    # Results CSV (one row per layer)
    rows = []
    for layer_name in ["app", "transport", "pcap", "dual", "triple"]:
        m = layer_best[layer_name]
        rows.append({
            "layer":       layer_name,
            "n_features":  n_feats_map[layer_name],
            "classifier":  m["name"],
            "f1":          m["f1"],
            "precision":   m["precision"],
            "recall":      m["recall"],
            "roc_auc":     m["roc_auc"],
            "cv_f1_mean":  m["cv_f1_mean"],
            "cv_f1_std":   m["cv_f1_std"],
        })
    csv_path = out_dir / "triple_fusion_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[SAVE] Results CSV ->{csv_path}")

    # ── Comparison plot ───────────────────────────────────────────────────────
    _make_plot(rows, sorted_feats, out_dir)

    print("\n" + "=" * 68)
    print("  TRIPLE FUSION EXPERIMENT COMPLETE")
    print("=" * 68)
    for r in rows:
        marker = " [NEW]" if r["layer"] == "triple" else ""
        print(f"  {r['layer']:10s}  {r['n_features']:3d} feats  "
              f"F1={r['f1']:.4f}  ROC={r['roc_auc']:.4f}{marker}")
    print(f"\n  Triple vs Dual:  {delta:+.4f} F1")
    print(f"  Output: {out_dir}")


def _make_plot(rows, sorted_feats, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available — skipping plot")
        return

    layer_names = [r["layer"] for r in rows]
    f1_vals     = [r["f1"]      for r in rows]
    roc_vals    = [r["roc_auc"] for r in rows]
    colors      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Triple Fusion: App + Transport + PCAP (56 features)", fontsize=13)

    # Left: F1 bar chart
    ax = axes[0]
    bars = ax.bar(layer_names, f1_vals, color=colors, alpha=0.87)
    for bar, val in zip(bars, f1_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    # Lower bound must clear the smallest bar (e.g. message-level PCAP,
    # which can be well below the other layers) or its bar and label
    # render clipped/invisible below the axes.
    ax.set_ylim(max(0.0, min(f1_vals) - 0.08), 1.02)
    ax.set_ylabel("F1 Score")
    ax.set_title("F1 Score by Detection Layer")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelsize=9)

    # Right: Top-10 feature importances (Triple layer)
    ax2 = axes[1]
    if sorted_feats:
        top10 = sorted_feats[:10]
        feat_labels = [f[0].replace("pcap_", "P:").replace("app_", "A:").replace("tp_", "T:")
                       for f, _ in top10]
        feat_vals   = [v for _, v in top10]
        feat_colors = [
            "#8172B2" if f[0].startswith("pcap_") else
            "#4C72B0" if f[0].startswith("app_") else
            "#DD8452"
            for f, _ in top10
        ]
        y_pos = range(len(top10) - 1, -1, -1)
        ax2.barh(list(y_pos), feat_vals, color=feat_colors, alpha=0.87)
        ax2.set_yticks(list(y_pos))
        ax2.set_yticklabels(feat_labels, fontsize=8)
        ax2.set_xlabel("Importance")
        ax2.set_title("Top-10 Features (Triple Fusion RF)")
        ax2.grid(axis="x", alpha=0.3)

        from matplotlib.patches import Patch
        legend_elems = [
            Patch(color="#4C72B0", label="Application (A:)"),
            Patch(color="#DD8452", label="Transport (T:)"),
            Patch(color="#8172B2", label="PCAP (P:)"),
        ]
        ax2.legend(handles=legend_elems, fontsize=8, loc="lower right")
    else:
        ax2.text(0.5, 0.5, "Feature importances\nnot available",
                 ha="center", va="center", transform=ax2.transAxes)

    # rect leaves headroom for fig.suptitle(); without it, tight_layout()
    # doesn't know about the suptitle and bbox_inches="tight" on save can
    # crop it (and the right subplot) off the saved image.
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    plot_path = out_dir / "triple_fusion_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] ->{plot_path}")


if __name__ == "__main__":
    main()
