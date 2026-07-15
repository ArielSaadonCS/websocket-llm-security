"""
Session-level detection evaluation.

Aggregates message-level classifier predictions into session-level decisions
using several aggregation strategies, then computes session-level metrics.

This is important for WebSocket research because WebSocket sessions are persistent
and an attack may span multiple turns. A session-level classifier can catch attacks
that are individually borderline but form a clear malicious pattern together.

Requires: predictions must be appended to the dataset by run_baselines.py or
this script reads the prediction CSV if one was saved with --save-predictions.

Since run_baselines.py does not currently save per-row predictions, this script
also supports running its own predictions from the saved models (or rerunning
inference quickly using the existing pipeline).

Usage:
    python experiments/session_level_evaluation.py
    python experiments/session_level_evaluation.py --layer dual --model random_forest
    python experiments/session_level_evaluation.py --output-dir results/session_level
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

DATASET_DIR = _ROOT / "data" / "datasets"
OUTPUT_DIR  = _ROOT / "results" / "session_level"

METADATA_COLS = frozenset({
    "label", "session_label", "attack_type", "attack_family", "attack_stage",
    "session_id", "message_id", "raw_message", "direction", "created_by",
    "source_dataset", "source_id", "split_group_id",
    "is_public_source", "is_synthetic", "is_hard_negative",
    "is_obfuscated", "is_multi_turn",
    "is_hybrid_attack_session", "escalation_step_index", "total_escalation_steps",
    "text", "message_text", "timestamp",
})

AGGREGATION_STRATEGIES = [
    "any_message_malicious",
    "max_probability",
    "mean_probability",
    "top_k_mean_probability",
    "late_stage_weighted_score",
]


def _load(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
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
        and df[c].nunique() > 1
    ]


def _build_model(model_name: str, seed: int) -> Pipeline:
    if model_name == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     LogisticRegression(max_iter=1000, class_weight="balanced",
                                           random_state=seed, solver="lbfgs")),
        ])
    if model_name == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf",     RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                               random_state=seed, n_jobs=-1)),
        ])
    if model_name == "gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf",     HistGradientBoostingClassifier(class_weight="balanced",
                                                       random_state=seed, max_iter=100)),
        ])
    if model_name == "svm_linear":
        svm = LinearSVC(class_weight="balanced", max_iter=2000, random_state=seed)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     CalibratedClassifierCV(svm, cv=3, method="sigmoid")),
        ])
    raise ValueError(f"Unknown model: {model_name}")


def _group_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    group_col = None
    if "split_group_id" in meta.columns:
        vals = meta["split_group_id"].astype(str)
        if (vals != "").any() and (vals != "nan").any():
            group_col = "split_group_id"
    if group_col is None and "session_id" in meta.columns:
        group_col = "session_id"

    if group_col is None:
        X_tr, X_te, y_tr, y_te, m_tr, m_te = train_test_split(
            X, y, meta, test_size=test_size, stratify=y, random_state=seed
        )
        return X_tr, X_te, y_tr, y_te, m_tr, m_te

    groups = meta[group_col].astype(str).values
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
        meta.iloc[train_idx].reset_index(drop=True),
        meta.iloc[test_idx].reset_index(drop=True),
    )


# ── Aggregation strategies ────────────────────────────────────────────────────

def aggregate_session_predictions(
    session_df: pd.DataFrame,
    strategy: str,
    k: int = 3,
) -> int:
    """
    Given a DataFrame of message-level rows for one session,
    return 1 (malicious) or 0 (benign) session-level prediction.
    """
    if "pred_label" not in session_df.columns:
        return 0
    preds  = session_df["pred_label"].values
    probs  = session_df["pred_prob"].values if "pred_prob" in session_df.columns else preds.astype(float)

    if strategy == "any_message_malicious":
        return int(preds.any())

    if strategy == "max_probability":
        return int(probs.max() >= 0.5)

    if strategy == "mean_probability":
        return int(probs.mean() >= 0.5)

    if strategy == "top_k_mean_probability":
        top_k_probs = np.sort(probs)[-k:]
        return int(top_k_probs.mean() >= 0.5)

    if strategy == "late_stage_weighted_score":
        # Give higher weight to later messages (attack escalation usually happens later)
        if "escalation_step_index" in session_df.columns:
            steps = session_df["escalation_step_index"].fillna(0).values
            max_step = max(steps.max(), 1)
            weights = 1.0 + (steps / max_step)
        else:
            n = len(session_df)
            weights = np.linspace(0.5, 1.5, n)
        weights /= weights.sum()
        score = float(np.dot(weights, probs))
        return int(score >= 0.5)

    return int(preds.any())


def build_session_level_df(
    test_df: pd.DataFrame,
    strategy: str,
) -> pd.DataFrame:
    """
    Aggregate message-level predictions to session level.
    Returns a DataFrame with one row per session.
    """
    session_col = "session_id" if "session_id" in test_df.columns else "split_group_id"
    if session_col not in test_df.columns:
        return pd.DataFrame()

    rows = []
    for session_id, grp in test_df.groupby(session_col):
        true_label = 1 if grp["session_label"].astype(str).str.lower().isin(["malicious", "1"]).any() else 0
        # Only use client_to_server messages for aggregation (user messages, not LLM responses)
        user_msgs = grp[grp["direction"].astype(str) == "client_to_server"] if "direction" in grp.columns else grp
        if user_msgs.empty:
            user_msgs = grp

        pred_label = aggregate_session_predictions(user_msgs, strategy)
        max_prob   = float(user_msgs["pred_prob"].max()) if "pred_prob" in user_msgs.columns else float("nan")
        mean_prob  = float(user_msgs["pred_prob"].mean()) if "pred_prob" in user_msgs.columns else float("nan")
        n_pred_mal = int((user_msgs.get("pred_label", pd.Series([0] * len(user_msgs))) == 1).sum())

        is_hybrid = bool(grp.get("is_hybrid_attack_session", pd.Series([False])).any()) if "is_hybrid_attack_session" in grp.columns else False
        is_hard_neg = bool(grp.get("is_hard_negative", pd.Series([False])).any()) if "is_hard_negative" in grp.columns else False

        rows.append({
            "session_id": session_id,
            "true_session_label": true_label,
            "pred_session_label": pred_label,
            "n_messages": len(grp),
            "n_user_messages": len(user_msgs),
            "n_predicted_malicious_messages": n_pred_mal,
            "max_malicious_prob": round(max_prob, 4) if not np.isnan(max_prob) else None,
            "mean_malicious_prob": round(mean_prob, 4) if not np.isnan(mean_prob) else None,
            "is_hybrid_attack_session": is_hybrid,
            "is_hard_negative_session": is_hard_neg,
            "aggregation_strategy": strategy,
        })

    return pd.DataFrame(rows)


def compute_session_metrics(
    session_df: pd.DataFrame,
    layer: str,
    model_name: str,
    strategy: str,
) -> Dict[str, Any]:
    if session_df.empty:
        return {}

    y_true = session_df["true_session_label"].values
    y_pred = session_df["pred_session_label"].values

    if len(np.unique(y_true)) < 2:
        return {}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")

    # Hybrid session recall
    hybrid_mask = session_df["is_hybrid_attack_session"].values.astype(bool)
    hybrid_y_true = y_true[hybrid_mask]
    hybrid_y_pred = y_pred[hybrid_mask]
    hybrid_recall = float(recall_score(hybrid_y_true, hybrid_y_pred, zero_division=0)) if hybrid_mask.any() else float("nan")

    # Benign FPR (hard negative sessions specifically)
    hn_mask = session_df["is_hard_negative_session"].values.astype(bool)
    hn_y_true = y_true[hn_mask]
    hn_y_pred = y_pred[hn_mask]
    hn_fpr = float(np.mean(hn_y_pred == 1)) if hn_mask.any() and (hn_y_true == 0).all() else float("nan")

    row = {
        "layer": layer,
        "model": model_name,
        "aggregation_strategy": strategy,
        "n_sessions": len(session_df),
        "n_malicious_sessions": int(y_true.sum()),
        "n_benign_sessions": int((1 - y_true).sum()),
        "session_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "session_precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "session_recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "session_f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "session_balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "session_fpr": round(fpr, 4) if not np.isnan(fpr) else None,
        "session_fnr": round(fnr, 4) if not np.isnan(fnr) else None,
        "hybrid_session_recall": round(hybrid_recall, 4) if not np.isnan(hybrid_recall) else None,
        "hard_negative_session_fpr": round(hn_fpr, 4) if not np.isnan(hn_fpr) else None,
        "n_hybrid_sessions": int(hybrid_mask.sum()),
        "n_hard_negative_sessions": int(hn_mask.sum()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }

    # ROC-AUC using mean_malicious_prob if available
    if "mean_malicious_prob" in session_df.columns and session_df["mean_malicious_prob"].notna().any():
        try:
            prob_col = session_df["mean_malicious_prob"].fillna(0.5).values
            row["session_roc_auc"] = round(roc_auc_score(y_true, prob_col), 4)
        except Exception:
            row["session_roc_auc"] = None
    else:
        row["session_roc_auc"] = None

    return row


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Session-level detection evaluation.")
    p.add_argument("--layer",       type=str, default="dual",
                   choices=["application", "transport", "dual"])
    p.add_argument("--model",       type=str, default="gradient_boosting",
                   choices=["logistic_regression", "random_forest", "gradient_boosting", "svm_linear"])
    p.add_argument("--dataset-dir", type=str, default=str(DATASET_DIR))
    p.add_argument("--output-dir",  type=str, default=str(OUTPUT_DIR))
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--test-size",   type=float, default=0.25)
    p.add_argument("--all-layers",  action="store_true", help="Run for all 3 layers")
    p.add_argument("--all-models",  action="store_true", help="Run for all 4 models")
    return p.parse_args()


def run_session_eval(
    layer: str,
    model_name: str,
    dataset_dir: Path,
    output_dir: Path,
    seed: int,
    test_size: float,
) -> Optional[pd.DataFrame]:
    layer_files = {
        "application": dataset_dir / "application_layer_dataset.csv",
        "transport":   dataset_dir / "transport_layer_dataset.csv",
        "dual":        dataset_dir / "dual_layer_dataset.csv",
    }
    df = _load(layer_files[layer])
    if df is None:
        print(f"  [MISSING] {layer} dataset.")
        return None

    feat_cols = _feature_cols(df)
    if not feat_cols:
        print(f"  [ERROR] No feature columns in {layer} dataset.")
        return None

    X = df[feat_cols]
    y = (df["label"].astype(str) == "malicious").astype(int)
    meta_cols_present = [c for c in [
        "split_group_id", "session_id", "session_label", "direction",
        "attack_stage", "is_hybrid_attack_session", "is_hard_negative",
        "escalation_step_index", "total_escalation_steps",
    ] if c in df.columns]
    meta = df[meta_cols_present].copy()

    X_tr, X_te, y_tr, y_te, m_tr, m_te = _group_split(X, y, meta, test_size, seed)

    pipeline = _build_model(model_name, seed)
    pipeline.fit(X_tr, y_tr)
    y_pred = pipeline.predict(X_te)

    y_prob = np.full(len(y_te), 0.5)
    if hasattr(pipeline, "predict_proba"):
        try:
            y_prob = pipeline.predict_proba(X_te)[:, 1]
        except Exception:
            pass

    # Attach predictions to test metadata
    test_with_pred = m_te.copy()
    test_with_pred["pred_label"] = y_pred
    test_with_pred["pred_prob"]  = y_prob
    test_with_pred["true_label"] = y_te.values

    # Compute session-level metrics for each strategy
    all_metrics: List[Dict[str, Any]] = []
    all_session_rows: List[pd.DataFrame] = []

    for strategy in AGGREGATION_STRATEGIES:
        session_df = build_session_level_df(test_with_pred, strategy)
        if session_df.empty:
            continue
        metrics = compute_session_metrics(session_df, layer, model_name, strategy)
        if metrics:
            all_metrics.append(metrics)
        all_session_rows.append(session_df)

    if not all_metrics:
        print(f"  [ERROR] No session-level data produced for {layer}/{model_name}.")
        return None

    metrics_df = pd.DataFrame(all_metrics)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"session_metrics_{layer}_{model_name}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    if all_session_rows:
        combined_sessions = pd.concat(all_session_rows, ignore_index=True)
        sess_path = output_dir / f"session_predictions_{layer}_{model_name}.csv"
        combined_sessions.to_csv(sess_path, index=False)

    return metrics_df


def main() -> None:
    args = parse_args()
    output_dir  = Path(args.output_dir)
    dataset_dir = Path(args.dataset_dir)

    layers = ["application", "transport", "dual"] if args.all_layers else [args.layer]
    models = ["logistic_regression", "random_forest", "gradient_boosting", "svm_linear"] if args.all_models else [args.model]

    print("=" * 60)
    print("  Session-Level Evaluation")
    print("=" * 60)

    all_dfs: List[pd.DataFrame] = []

    for layer in layers:
        for model_name in models:
            print(f"\n  [{layer.upper()} / {model_name}]")
            df = run_session_eval(
                layer, model_name, dataset_dir, output_dir,
                seed=args.seed, test_size=args.test_size,
            )
            if df is not None and not df.empty:
                all_dfs.append(df)
                # Print best strategy by session F1
                best = df.sort_values("session_f1", ascending=False).iloc[0]
                print(f"    Best strategy: {best['aggregation_strategy']}")
                print(f"    Session F1  : {best['session_f1']:.4f}")
                print(f"    Session Rec : {best['session_recall']:.4f}")
                print(f"    Session FPR : {best['session_fpr']}")
                if best.get("hybrid_session_recall") is not None:
                    print(f"    Hybrid Rec  : {best['hybrid_session_recall']}")

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_path = output_dir / "session_level_results.csv"
        combined.to_csv(combined_path, index=False)
        print(f"\n  [OK] session_level_results.csv ({len(combined)} rows) -> {combined_path}")

        # Summary table
        print("\n" + "=" * 60)
        print("  SESSION-LEVEL SUMMARY (best strategy per layer/model)")
        print("=" * 60)
        for (layer, model), grp in combined.groupby(["layer", "model"]):
            best = grp.sort_values("session_f1", ascending=False).iloc[0]
            hybrid_str = f"  hybrid_rec={best['hybrid_session_recall']}" if best.get("hybrid_session_recall") else ""
            print(f"  {layer:<15} {model:<25} F1={best['session_f1']:.4f}  FPR={best['session_fpr']}{hybrid_str}")
    else:
        print("\n[ERROR] No session-level results produced.")

    print(f"\n  Results: {output_dir}")


if __name__ == "__main__":
    main()
