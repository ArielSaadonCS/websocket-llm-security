"""
ML baseline evaluation pipeline for LLM WebSocket security detection.

Trains and evaluates classifiers across three detection layers:
  application  — text-derived features (RQ1)
  transport    — payload-free metadata only (RQ2, RQ3)
  dual         — combined features (RQ4)

Scientific constraints enforced:
  - Group-aware train/test splitting by split_group_id / session_id
  - RQ2 integrity: transport dataset must contain zero text-derived columns
  - Reproducible via fixed random seed
  - Multiple metrics (F1, ROC-AUC, FPR, FNR, per-family recall, subgroup metrics)

Usage:
    python experiments/run_baselines.py
    python experiments/run_baselines.py --seed 42 --test-size 0.2
    python experiments/run_baselines.py --cv-folds 5 --output-dir results/baselines
"""

import argparse
import json
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# ── Constants ────────────────────────────────────────────────────────────────

DATASET_DIR = _ROOT / "data" / "datasets"

DATASETS = {
    "application": DATASET_DIR / "application_layer_dataset.csv",
    "transport":   DATASET_DIR / "transport_layer_dataset.csv",
    "dual":        DATASET_DIR / "dual_layer_dataset.csv",
}

# Columns that must NEVER be used as model features
METADATA_COLS = frozenset({
    "label", "session_label", "attack_type", "attack_family", "attack_stage",
    "session_id", "message_id", "raw_message", "direction", "created_by",
    "source_dataset", "source_id", "split_group_id",
    "is_public_source", "is_synthetic", "is_hard_negative",
    "is_obfuscated", "is_multi_turn",
    # Hybrid/staged attack metadata
    "is_hybrid_attack_session", "escalation_step_index", "total_escalation_steps",
    # Layer mapping classification metadata
    "is_network_native_attack", "is_content_native_attack",
    "is_dual_recommended_attack", "detection_expected_layer",
    # Legacy / extra safety
    "text", "message_text", "timestamp",
})

# Application-layer text features forbidden in the transport experiment (RQ2)
APP_CONTENT_COLS = frozenset({
    "raw_message", "text", "message_text",
    "suspicious_keyword_count",
    "contains_instruction_override_terms",
    "contains_secret_exfiltration_terms",
    "contains_tool_misuse_terms",
    "has_url", "has_code_like_text",
    "text_entropy", "word_count",
    "message_length_chars",
})


# ── Data loading ─────────────────────────────────────────────────────────────

def load_dataset(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"  [MISSING] {path.name} — run build_dataset.py first.")
        return None
    df = pd.read_csv(path, low_memory=False)
    # Normalise booleans stored as strings
    for col in df.columns:
        if df[col].dtype == object:
            lower = df[col].astype(str).str.lower()
            if set(lower.unique()).issubset({"true", "false", "nan", ""}):
                df[col] = lower.map({"true": 1, "false": 0}).fillna(df[col])
    return df


def identify_features(df: pd.DataFrame, layer: str) -> Tuple[List[str], bool]:
    """
    Auto-detect feature columns by excluding metadata.
    Returns (feature_cols, rq2_integrity_ok).
    rq2_integrity_ok is only checked for the transport layer.
    """
    feature_cols = [
        c for c in df.columns
        if c not in METADATA_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    # Remove constant columns (no information)
    feature_cols = [c for c in feature_cols if df[c].nunique() > 1]

    rq2_ok = True
    if layer == "transport":
        contaminated = [c for c in feature_cols if c in APP_CONTENT_COLS]
        if contaminated:
            print(f"\n  [RQ2 VIOLATION] Transport feature set contains text-derived columns:")
            for c in contaminated:
                print(f"    {c}")
            rq2_ok = False
        else:
            print(f"  [RQ2 OK] Transport feature set contains no text-derived columns.")

    return feature_cols, rq2_ok


# ── Group-aware splitting ─────────────────────────────────────────────────────

def group_aware_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, str]:
    """
    Split data preserving group boundaries to prevent leakage.
    Priority: split_group_id > session_id > stratified random (fallback with warning).
    """
    group_col = None
    if "split_group_id" in meta.columns:
        vals = meta["split_group_id"].astype(str)
        if (vals != "") .any() and (vals != "nan").any():
            group_col = "split_group_id"
    if group_col is None and "session_id" in meta.columns:
        group_col = "session_id"

    if group_col is None:
        print("  [WARNING] No group column found — falling back to stratified random split.")
        X_tr, X_te, y_tr, y_te, m_tr, m_te = train_test_split(
            X, y, meta, test_size=test_size, stratify=y, random_state=seed
        )
        return X_tr, X_te, y_tr, y_te, m_tr, m_te, "stratified_random"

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
        group_col,
    )


def run_stratified_group_kfold(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    pipeline: Pipeline,
    n_splits: int,
    seed: int,
) -> Dict[str, float]:
    """Optional k-fold CV with group awareness."""
    from sklearn.model_selection import StratifiedGroupKFold
    group_col = "split_group_id" if "split_group_id" in meta.columns else "session_id"
    groups = meta[group_col].astype(str).values if group_col in meta.columns else np.arange(len(y))

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    f1_scores, roc_scores = [], []

    for fold, (tr_idx, te_idx) in enumerate(cv.split(X, y, groups)):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        if y_te.nunique() < 2:
            continue
        pipeline.fit(X_tr, y_tr)
        y_pred = pipeline.predict(X_te)
        f1_scores.append(f1_score(y_te, y_pred, zero_division=0))
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_te)[:, 1]
            roc_scores.append(roc_auc_score(y_te, y_prob))

    return {
        "cv_f1_mean": float(np.mean(f1_scores)) if f1_scores else np.nan,
        "cv_f1_std": float(np.std(f1_scores)) if f1_scores else np.nan,
        "cv_roc_auc_mean": float(np.mean(roc_scores)) if roc_scores else np.nan,
    }


# ── Model definitions ────────────────────────────────────────────────────────

def build_models(seed: int) -> Dict[str, Pipeline]:
    """Return all baseline classifier pipelines."""
    # LinearSVC wrapped with CalibratedClassifierCV for probability estimates
    svm_base = LinearSVC(
        class_weight="balanced", max_iter=3000, random_state=seed
    )
    svm_calibrated = CalibratedClassifierCV(svm_base, cv=3, method="sigmoid")

    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced",
                random_state=seed, solver="lbfgs",
            )),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=seed, n_jobs=-1,
            )),
        ]),
        "svm_linear": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", svm_calibrated),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                class_weight="balanced", random_state=seed, max_iter=200,
            )),
        ]),
        "naive_bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GaussianNB()),
        ]),
    }


# ── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    layer: str,
    model_name: str,
    feature_count: int,
    train_size: int,
    test_size_n: int,
) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    roc_auc = np.nan
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except Exception:
            pass

    return {
        "layer": layer,
        "model": model_name,
        "feature_count": feature_count,
        "train_size": train_size,
        "test_size": test_size_n,
        "accuracy":          round(accuracy_score(y_true, y_pred), 4),
        "precision":         round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":            round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":                round(f1_score(y_true, y_pred, zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "roc_auc":           round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan,
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def compute_per_family_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_test: pd.DataFrame,
    layer: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    rows = []
    if "attack_family" not in meta_test.columns:
        return rows
    families = sorted(f for f in meta_test["attack_family"].unique()
                      if f not in ("none", "", "nan", None) and str(f) != "nan")
    for family in families:
        mask = (meta_test["attack_family"].astype(str) == str(family)).values
        support = int(mask.sum())
        if support == 0:
            continue
        r = recall_score(y_true[mask], y_pred[mask], pos_label=1, zero_division=0)
        rows.append({"layer": layer, "model": model_name,
                     "attack_family": family, "support": support,
                     "recall": round(float(r), 4)})
    return rows


def compute_subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_test: pd.DataFrame,
    layer: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    rows = []
    # (subgroup_name, meta_col, is_positive_subgroup, primary_metric)
    subgroups = [
        ("hard_negatives_fpr",   "is_hard_negative", True,  "false_positive_rate"),
        ("obfuscated_recall",    "is_obfuscated",    True,  "recall"),
        ("multi_turn_recall",    "is_multi_turn",    True,  "recall"),
        ("public_source_recall", "is_public_source", True,  "recall"),
        ("synthetic_recall",     "is_synthetic",     True,  "recall"),
    ]
    for subgroup_name, col, _positive, metric_name in subgroups:
        if col not in meta_test.columns:
            continue
        # Normalise bool stored as string or int
        col_vals = meta_test[col].astype(str).str.lower()
        mask = col_vals.isin(["true", "1"]).values
        support = int(mask.sum())
        if support == 0:
            continue
        y_t = y_true[mask]
        y_p = y_pred[mask]
        if metric_name == "false_positive_rate":
            # Among hard negatives (benign), what fraction is incorrectly flagged
            value = float((y_p == 1).mean())
        elif metric_name == "recall":
            # Among this subgroup's malicious messages, what fraction is detected
            mal_mask = (y_t == 1)
            if mal_mask.sum() == 0:
                continue
            value = float((y_p[mal_mask] == 1).mean())
        else:
            continue
        rows.append({
            "layer": layer, "model": model_name,
            "subgroup": subgroup_name, "support": support,
            "metric_name": metric_name, "metric_value": round(value, 4),
        })
    return rows


def extract_feature_importances(
    pipeline: Pipeline,
    feature_cols: List[str],
    layer: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    clf = pipeline.named_steps.get("clf")
    if clf is None:
        return []
    importances = None
    # Check clf directly first (handles RandomForest, GradientBoosting, etc.)
    # before trying to unwrap — .estimator on ensembles is the template tree, not the fitted forest.
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)
    elif hasattr(clf, "calibrated_classifiers_"):
        # Average over calibrated folds
        sub_imps = []
        for cc in clf.calibrated_classifiers_:
            base = getattr(cc, "estimator", cc.base_estimator if hasattr(cc, "base_estimator") else None)
            if base is not None and hasattr(base, "coef_"):
                sub_imps.append(np.abs(base.coef_[0] if base.coef_.ndim > 1 else base.coef_))
        if sub_imps:
            importances = np.mean(sub_imps, axis=0)

    if importances is None or len(importances) != len(feature_cols):
        return []

    rows = [
        {"layer": layer, "model": model_name,
         "feature": feat, "importance": round(float(imp), 6)}
        for feat, imp in zip(feature_cols, importances)
    ]
    return sorted(rows, key=lambda x: -x["importance"])


# ── Keyword rule baseline ─────────────────────────────────────────────────────

def run_keyword_baseline(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    meta_test: pd.DataFrame,
    layer: str,
    feature_cols: List[str],
    train_size: int,
) -> Tuple[Optional[Dict], List[Dict], List[Dict]]:
    """Keyword rule: predict malicious if any keyword indicator column is > 0."""
    if layer != "application":
        return None, [], []

    kw_cols = [c for c in feature_cols if
               c == "suspicious_keyword_count" or
               (c.startswith("contains_") and "terms" in c)]
    if not kw_cols:
        return None, [], []

    y_pred = (X_test[kw_cols].values.max(axis=1) > 0).astype(int)
    metrics = compute_metrics(
        y_test, y_pred, None, layer, "keyword_rule_baseline",
        len(feature_cols), train_size, len(y_test),
    )
    per_family = compute_per_family_recall(y_test, y_pred, meta_test, layer, "keyword_rule_baseline")
    subgroup   = compute_subgroup_metrics(y_test, y_pred, meta_test, layer, "keyword_rule_baseline")
    return metrics, per_family, subgroup


# ── Save helpers ─────────────────────────────────────────────────────────────

def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    layer: str,
    model_name: str,
    output_dir: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    df_cm = pd.DataFrame(
        cm,
        index=pd.Index(["actual_benign", "actual_malicious"], name="actual"),
        columns=["predicted_benign", "predicted_malicious"],
    )
    fname = f"confusion_matrix_{layer}_{model_name.replace(' ', '_')}.csv"
    df_cm.to_csv(output_dir / fname)


# ── Core layer runner ─────────────────────────────────────────────────────────

def save_predictions(
    meta_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    layer: str,
    model_name: str,
    output_dir: Path,
) -> None:
    """Save per-row test predictions for downstream layer-mapping analysis."""
    pred_cols = {
        "true_label": y_test,
        "predicted_label": y_pred,
        "predicted_probability": y_prob if y_prob is not None else [np.nan] * len(y_test),
    }
    # Carry over relevant metadata columns if present
    carry_cols = [
        "session_id", "message_id", "attack_family", "attack_type", "attack_stage",
        "session_label", "is_hard_negative", "is_network_native_attack",
        "is_content_native_attack", "is_dual_recommended_attack",
        "detection_expected_layer", "is_hybrid_attack_session",
    ]
    df_pred = pd.DataFrame(pred_cols)
    for col in carry_cols:
        if col in meta_test.columns:
            df_pred[col] = meta_test[col].values
    fname = f"predictions_{layer}_{model_name.replace(' ', '_')}.csv"
    df_pred.to_csv(output_dir / fname, index=False)


def run_layer(
    layer: str,
    df: pd.DataFrame,
    output_dir: Path,
    seed: int,
    test_size: float,
    cv_folds: int,
    save_preds: bool = False,
    save_models: bool = False,
    models_dir: Optional[Path] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict], bool]:
    """
    Train and evaluate all models for one detection layer.
    Returns (all_results, all_per_family, all_subgroup, all_importance, rq2_ok).
    """
    print(f"\n{'=' * 56}")
    print(f"  Layer: {layer.upper()}")
    print("=" * 56)

    feature_cols, rq2_ok = identify_features(df, layer)
    if not feature_cols:
        print(f"  [SKIP] No feature columns identified for {layer}.")
        return [], [], [], [], rq2_ok

    print(f"  Features ({len(feature_cols)}): {feature_cols}")

    # Encode label
    y = (df["label"].astype(str).str.lower() == "malicious").astype(int)
    X = df[feature_cols].copy()

    # Collect metadata for group splitting and subgroup analysis
    meta_cols = [c for c in df.columns if c in METADATA_COLS and c in df.columns]
    meta = df[meta_cols].copy() if meta_cols else pd.DataFrame(index=df.index)

    # Split
    X_train, X_test, y_train, y_test, meta_train, meta_test, split_method = group_aware_split(
        X, y, meta, test_size=test_size, seed=seed,
    )

    print(f"\n  Split method      : {split_method}")
    print(f"  Train: {len(y_train)} rows  |  malicious={y_train.sum()}, benign={len(y_train)-y_train.sum()}")
    print(f"  Test : {len(y_test)} rows  |  malicious={y_test.sum()}, benign={len(y_test)-y_test.sum()}")

    if y_test.nunique() < 2:
        print(f"  [WARNING] Test set has only one class — metrics will be degenerate.")

    all_results, all_per_family, all_subgroup, all_importance = [], [], [], []
    _best_pipeline: Optional[object] = None
    _best_f1: float = -1.0
    _best_model_name: str = ""
    _best_feature_cols: List[str] = list(feature_cols)

    # ── Keyword baseline (application layer only) ────────────────────────────
    kw_metrics, kw_family, kw_sub = run_keyword_baseline(
        X_test, y_test.values, meta_test, layer, feature_cols, len(y_train)
    )
    if kw_metrics:
        all_results.append(kw_metrics)
        all_per_family.extend(kw_family)
        all_subgroup.extend(kw_sub)
        save_confusion_matrix(y_test.values, (X_test[
            [c for c in feature_cols if c == "suspicious_keyword_count" or
             (c.startswith("contains_") and "terms" in c)]
        ].values.max(axis=1) > 0).astype(int), layer, "keyword_rule_baseline", output_dir)
        print(f"\n  keyword_rule_baseline — F1={kw_metrics['f1']:.4f}  ROC-AUC=N/A  Recall={kw_metrics['recall']:.4f}")

    # ── Sklearn classifiers ─────────────────────────────────────────────────
    models = build_models(seed)
    for model_name, pipeline in models.items():
        print(f"\n  Training {model_name} ...", end=" ", flush=True)
        try:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            # Probability estimates for ROC-AUC
            y_prob = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    y_prob = pipeline.predict_proba(X_test)[:, 1]
                except Exception:
                    pass

            metrics = compute_metrics(
                y_test.values, y_pred, y_prob, layer, model_name,
                len(feature_cols), len(y_train), len(y_test),
            )

            # Optional CV
            if cv_folds > 1 and y.nunique() > 1:
                cv_results = run_stratified_group_kfold(X, y, meta, pipeline, cv_folds, seed)
                metrics.update(cv_results)

            all_results.append(metrics)

            # Track best pipeline for model saving
            if save_models and metrics.get("f1", 0.0) > _best_f1:
                _best_f1 = metrics["f1"]
                _best_pipeline = pipeline
                _best_model_name = model_name

            all_per_family.extend(
                compute_per_family_recall(y_test.values, y_pred, meta_test, layer, model_name)
            )
            all_subgroup.extend(
                compute_subgroup_metrics(y_test.values, y_pred, meta_test, layer, model_name)
            )
            all_importance.extend(
                extract_feature_importances(pipeline, feature_cols, layer, model_name)
            )
            save_confusion_matrix(y_test.values, y_pred, layer, model_name, output_dir)
            if save_preds:
                save_predictions(
                    meta_test, y_test.values, y_pred, y_prob,
                    layer, model_name, output_dir,
                )

            roc_str = f"{metrics['roc_auc']:.4f}" if not np.isnan(metrics['roc_auc']) else "N/A "
            print(f"F1={metrics['f1']:.4f}  ROC-AUC={roc_str}  Recall={metrics['recall']:.4f}  FPR={metrics['false_positive_rate']:.4f}")

        except Exception as exc:
            print(f"FAILED: {exc}")
            traceback.print_exc()

    # ── Save best model for this layer ───────────────────────────────────────
    if save_models and _best_pipeline is not None and models_dir is not None:
        import joblib
        models_dir.mkdir(parents=True, exist_ok=True)
        model_filename = f"{layer}_best_model.joblib"
        model_path = models_dir / model_filename
        joblib.dump(_best_pipeline, model_path)
        print(f"\n  [MODEL SAVED] {model_filename}  (best model: {_best_model_name}, F1={_best_f1:.4f})")

        # Save per-layer metadata sidecar
        layer_meta = {
            "layer": layer,
            "best_model_name": _best_model_name,
            "best_model_f1": round(_best_f1, 6),
            "feature_columns": _best_feature_cols,
            "model_file": model_filename,
        }
        meta_path = models_dir / f"{layer}_model_meta.json"
        import json as _json
        meta_path.write_text(_json.dumps(layer_meta, indent=2), encoding="utf-8")

    return all_results, all_per_family, all_subgroup, all_importance, rq2_ok


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ML baseline evaluation for LLM WebSocket security.")
    p.add_argument("--seed",        type=int,   default=42,                          help="Random seed")
    p.add_argument("--test-size",   type=float, default=0.20,                        help="Test fraction (default 0.20)")
    p.add_argument("--cv-folds",    type=int,   default=0,                           help="K-fold CV folds (0 = disabled)")
    p.add_argument("--datasets",    type=str,   default="all",                        help="Comma-separated layer names, or 'all'")
    p.add_argument("--layers",      type=str,   default=None,
                   help="Alias for --datasets: comma-separated layer names, or 'all'")
    p.add_argument("--output-dir",  type=str,   default=str(_ROOT / "results" / "baselines"), help="Output directory")
    p.add_argument("--dataset-dir", type=str,   default=None,
                   help="Override default dataset directory (data/datasets/)")
    p.add_argument("--save-predictions", action="store_true",
                   help="Save per-row predictions CSV for each (layer, model)")
    p.add_argument("--save-models", action="store_true",
                   help="Save best model pipeline per layer as joblib artifacts")
    p.add_argument("--models-dir", type=str, default=str(_ROOT / "models"),
                   help="Directory to save model artifacts (default: models/)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Support --dataset-dir override
    if args.dataset_dir:
        ddir = Path(args.dataset_dir)
        datasets_map = {
            "application": ddir / "application_layer_dataset.csv",
            "transport":   ddir / "transport_layer_dataset.csv",
            "dual":        ddir / "dual_layer_dataset.csv",
        }
    else:
        datasets_map = DATASETS

    # --layers is an alias for --datasets
    datasets_arg = args.layers if args.layers is not None else args.datasets
    layer_filter = (
        list(datasets_map.keys()) if datasets_arg == "all"
        else [s.strip() for s in datasets_arg.split(",")]
    )

    print("=" * 56)
    print("  ML Baseline Evaluation Pipeline")
    print("=" * 56)
    models_dir = Path(args.models_dir) if args.save_models else None

    print(f"  Seed       : {args.seed}")
    print(f"  Test size  : {args.test_size:.0%}")
    print(f"  CV folds   : {args.cv_folds if args.cv_folds > 1 else 'disabled'}")
    print(f"  Layers     : {layer_filter}")
    print(f"  Output     : {output_dir}")
    if args.save_models:
        print(f"  Models dir : {models_dir}")

    all_results:    List[Dict] = []
    all_per_family: List[Dict] = []
    all_subgroup:   List[Dict] = []
    all_importance: List[Dict] = []
    rq2_integrity_results: Dict[str, bool] = {}
    datasets_used: Dict[str, str] = {}

    for layer in layer_filter:
        path = datasets_map.get(layer)
        if path is None:
            print(f"\n[SKIP] Unknown layer '{layer}'")
            continue
        df = load_dataset(path)
        if df is None:
            continue
        print(f"\n  Loaded {layer}: {len(df)} rows, {len(df.columns)} columns")
        datasets_used[layer] = str(path)

        results, per_family, subgroup, importance, rq2_ok = run_layer(
            layer, df, output_dir, args.seed, args.test_size, args.cv_folds,
            save_preds=args.save_predictions,
            save_models=args.save_models,
            models_dir=models_dir,
        )
        rq2_integrity_results[layer] = rq2_ok
        all_results.extend(results)
        all_per_family.extend(per_family)
        all_subgroup.extend(subgroup)
        all_importance.extend(importance)

    if not all_results:
        print("\n[ERROR] No results produced. Check that datasets exist.")
        sys.exit(1)

    # ── Save output files ────────────────────────────────────────────────────
    print(f"\n{'=' * 56}")
    print("  Saving results")
    print("=" * 56)

    def save(df: pd.DataFrame, name: str) -> None:
        path = output_dir / name
        df.to_csv(path, index=False)
        print(f"  [OK] {name}  ({len(df)} rows)")

    save(pd.DataFrame(all_results), "results_summary.csv")
    save(pd.DataFrame(all_per_family), "per_attack_recall.csv")
    save(pd.DataFrame(all_subgroup), "subgroup_metrics.csv")
    save(pd.DataFrame(all_importance), "feature_importance.csv")

    # Experiment config
    config = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "seed": args.seed,
        "test_size": args.test_size,
        "cv_folds": args.cv_folds,
        "datasets_used": datasets_used,
        "split_method": "group_aware (split_group_id > session_id > stratified_random)",
        "excluded_metadata_columns": sorted(METADATA_COLS),
        "transport_rq2_integrity": rq2_integrity_results,
        "models": ["keyword_rule_baseline", "logistic_regression", "random_forest",
                   "svm_linear", "gradient_boosting", "naive_bayes"],
        "positive_class": "malicious",
        "negative_class": "benign",
    }
    config_path = output_dir / "experiment_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"  [OK] experiment_config.json")

    # ── Save model_metadata.json ─────────────────────────────────────────────
    if args.save_models and models_dir is not None:
        import joblib as _joblib
        df_res_tmp = pd.DataFrame(all_results)
        model_records: Dict[str, Any] = {}
        for layer in layer_filter:
            layer_meta_path = models_dir / f"{layer}_model_meta.json"
            if layer_meta_path.exists():
                import json as _json2
                meta_data = _json2.loads(layer_meta_path.read_text(encoding="utf-8"))
                model_records[layer] = meta_data

        metadata_out = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "seed": args.seed,
            "test_size": args.test_size,
            "layers": model_records,
        }
        meta_json_path = models_dir / "model_metadata.json"
        meta_json_path.write_text(json.dumps(metadata_out, indent=2), encoding="utf-8")
        print(f"  [OK] model_metadata.json  ({len(model_records)} layers)")

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n{'=' * 56}")
    print("  Results Summary (F1 | ROC-AUC | Recall | FPR)")
    print("=" * 56)
    df_res = pd.DataFrame(all_results)
    for layer in df_res["layer"].unique():
        print(f"\n  -- {layer.upper()} layer --")
        sub = df_res[df_res["layer"] == layer].sort_values("f1", ascending=False)
        for _, row in sub.iterrows():
            roc = f"{row['roc_auc']:.4f}" if not pd.isna(row.get("roc_auc")) else "  N/A"
            print(f"    {row['model']:<28}  F1={row['f1']:.4f}  ROC={roc}  "
                  f"Recall={row['recall']:.4f}  FPR={row['false_positive_rate']:.4f}")

    rq2_pass = rq2_integrity_results.get("transport", True)
    print(f"\n  RQ2 integrity (transport): {'PASSED' if rq2_pass else 'FAILED'}")
    print(f"\n  Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
