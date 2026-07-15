"""
Ablation studies for the LLM WebSocket security detection pipeline.

Evaluates the impact of removing specific feature groups to identify shortcuts,
understand which features drive performance, and assess whether results are robust.

Layers x ablations x models → ablation_results.csv + ablation_summary.md

Usage:
    python experiments/run_ablation_studies.py
    python experiments/run_ablation_studies.py --seed 42 --output-dir results/ablations
    python experiments/run_ablation_studies.py --layers application transport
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
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_DIR = _ROOT / "data" / "datasets"
OUTPUT_DIR  = _ROOT / "results" / "ablations"

METADATA_COLS = frozenset({
    "label", "session_label", "attack_type", "attack_family", "attack_stage",
    "session_id", "message_id", "raw_message", "direction", "created_by",
    "source_dataset", "source_id", "split_group_id",
    "is_public_source", "is_synthetic", "is_hard_negative",
    "is_obfuscated", "is_multi_turn",
    "is_hybrid_attack_session", "escalation_step_index", "total_escalation_steps",
    "text", "message_text", "timestamp",
})

APP_CONTENT_COLS = frozenset({
    "raw_message", "text", "message_text",
    "suspicious_keyword_count", "contains_instruction_override_terms",
    "contains_secret_exfiltration_terms", "contains_tool_misuse_terms",
    "has_url", "has_code_like_text", "text_entropy", "word_count",
    "message_length_chars",
})

# ── Feature group definitions ─────────────────────────────────────────────────

# Feature groups for the application layer
APP_KEYWORD_COLS = {
    "suspicious_keyword_count", "contains_instruction_override_terms",
    "contains_secret_exfiltration_terms", "contains_tool_misuse_terms",
}
APP_LENGTH_COLS  = {"message_length_chars", "word_count"}
APP_ENTROPY_COLS = {"text_entropy"}
APP_JSON_COLS    = set()  # may be absent if not in CSV
APP_URL_CODE_COLS = {"has_url", "has_code_like_text"}
APP_SEMANTIC_FLAGS = APP_KEYWORD_COLS | APP_URL_CODE_COLS

# Feature groups for the transport layer
TP_SIZE_COLS     = {"payload_size_bytes"}
TP_TIMING_COLS   = {"time_since_previous_message_ms", "time_since_prev_sec"}
TP_COUNTER_COLS  = {
    "session_message_count_so_far", "cumulative_bytes_sent",
    "cumulative_bytes_received", "total_bytes_in_session",
    "message_index_in_session",
}
TP_DIRECTION_COLS = {"is_client_to_server", "byte_direction_ratio"}


def _ablation_specs(layer: str, feature_cols: List[str]) -> Dict[str, List[str]]:
    """Return named ablation → feature list mapping for the given layer."""
    all_f = list(feature_cols)

    def _drop(base: List[str], to_remove: set) -> List[str]:
        return [f for f in base if f not in to_remove]

    def _keep(base: List[str], to_keep: set) -> List[str]:
        kept = [f for f in base if f in to_keep]
        return kept if kept else ["__empty__"]

    if layer == "application":
        # resolve which app columns actually exist in this dataset
        kw   = {c for c in APP_KEYWORD_COLS   if c in feature_cols}
        ln   = {c for c in APP_LENGTH_COLS     if c in feature_cols}
        ent  = {c for c in APP_ENTROPY_COLS    if c in feature_cols}
        uc   = {c for c in APP_URL_CODE_COLS   if c in feature_cols}
        sem  = kw | uc
        stat = ln | ent
        return {
            "all_features":            all_f,
            "no_keyword_features":     _drop(all_f, kw),
            "no_length_features":      _drop(all_f, ln),
            "no_entropy_features":     _drop(all_f, ent),
            "no_url_code_features":    _drop(all_f, uc),
            "statistical_only":        _keep(all_f, stat),
            "keyword_only":            _keep(all_f, kw),
            "no_keyword_no_length":    _drop(all_f, kw | ln),
            "no_high_risk_semantic_flags": _drop(all_f, sem),
            "entropy_length_only":     _keep(all_f, ln | ent),
        }

    if layer == "transport":
        sz  = {c for c in TP_SIZE_COLS    if c in feature_cols}
        tm  = {c for c in TP_TIMING_COLS  if c in feature_cols}
        cnt = {c for c in TP_COUNTER_COLS if c in feature_cols}
        dr  = {c for c in TP_DIRECTION_COLS if c in feature_cols}
        return {
            "all_metadata":          all_f,
            "no_payload_size":       _drop(all_f, sz),
            "no_timing":             _drop(all_f, tm),
            "no_session_counters":   _drop(all_f, cnt),
            "timing_only":           _keep(all_f, tm),
            "size_only":             _keep(all_f, sz),
            "counters_only":         _keep(all_f, cnt),
            "direction_only":        _keep(all_f, dr),
            "no_direction_features": _drop(all_f, dr),
            "no_payload_no_timing":  _drop(all_f, sz | tm),
        }

    if layer == "dual":
        # Dual layer has app_* and tp_* prefixes
        app_cols = {c for c in feature_cols if c.startswith("app_")}
        tp_cols  = {c for c in feature_cols if c.startswith("tp_")}
        app_kw   = {c for c in app_cols if any(k in c for k in ["keyword", "instruction", "exfiltration", "tool_misuse", "url", "code"])}
        app_stat = app_cols - app_kw
        tp_sz    = {c for c in tp_cols if "payload" in c or "size" in c}
        tp_tm    = {c for c in tp_cols if "time" in c}
        tp_meta  = tp_cols - tp_sz - tp_tm
        return {
            "all_dual":                   all_f,
            "application_only_from_dual": _keep(all_f, app_cols),
            "transport_only_from_dual":   _keep(all_f, tp_cols),
            "no_keyword_features":        _drop(all_f, app_kw),
            "no_transport_size":          _drop(all_f, tp_sz),
            "no_transport_timing":        _drop(all_f, tp_tm),
            "no_application_text_stats":  _drop(all_f, app_stat),
            "no_application_semantic_flags": _drop(all_f, app_kw),
            "no_metadata_features":       _drop(all_f, tp_meta),
            "no_content_features":        _keep(all_f, tp_cols),
        }

    return {"all_features": all_f}


# ── Models ────────────────────────────────────────────────────────────────────

def _build_models(seed: int) -> Dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     LogisticRegression(
                max_iter=1000, class_weight="balanced",
                random_state=seed, solver="lbfgs",
            )),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf",     RandomForestClassifier(
                n_estimators=100, class_weight="balanced",
                random_state=seed, n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf",     HistGradientBoostingClassifier(
                class_weight="balanced", random_state=seed, max_iter=100,
            )),
        ]),
    }


# ── Data loading ──────────────────────────────────────────────────────────────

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


# ── Group-aware split (replicating run_baselines.py logic) ───────────────────

def _group_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    group_col = None
    if "split_group_id" in meta.columns:
        vals = meta["split_group_id"].astype(str)
        if (vals != "").any() and (vals != "nan").any():
            group_col = "split_group_id"
    if group_col is None and "session_id" in meta.columns:
        group_col = "session_id"

    if group_col is None:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        return X_tr, X_te, y_tr, y_te

    groups = meta[group_col].astype(str).values
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )


# ── Single ablation run ───────────────────────────────────────────────────────

def _run_one(
    layer: str,
    ablation_name: str,
    feat_list: List[str],
    df: pd.DataFrame,
    models: Dict[str, Pipeline],
    test_size: float,
    seed: int,
) -> List[Dict[str, Any]]:
    if "__empty__" in feat_list or len(feat_list) == 0:
        print(f"    [SKIP] {ablation_name} — no features after ablation.")
        return []

    X = df[feat_list].copy()
    y = (df["label"].astype(str) == "malicious").astype(int)
    meta = df[[c for c in ["split_group_id", "session_id"] if c in df.columns]].copy()

    X_tr, X_te, y_tr, y_te = _group_split(X, y, meta, test_size, seed)

    if y_te.nunique() < 2:
        print(f"    [SKIP] {ablation_name} — single class in test split.")
        return []

    results = []
    for model_name, pipeline in models.items():
        try:
            pipeline.fit(X_tr, y_tr)
            y_pred = pipeline.predict(X_te)
            y_prob = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    y_prob = pipeline.predict_proba(X_te)[:, 1]
                except Exception:
                    pass

            tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()
            f1  = f1_score(y_te, y_pred, zero_division=0)
            roc = roc_auc_score(y_te, y_prob) if y_prob is not None else float("nan")
            fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
            fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")

            results.append({
                "layer": layer,
                "ablation_name": ablation_name,
                "model": model_name,
                "feature_count": len(feat_list),
                "accuracy": round(accuracy_score(y_te, y_pred), 4),
                "precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_te, y_pred, zero_division=0), 4),
                "f1": round(f1, 4),
                "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
                "balanced_accuracy": round(balanced_accuracy_score(y_te, y_pred), 4),
                "fpr": round(fpr, 4) if not np.isnan(fpr) else None,
                "fnr": round(fnr, 4) if not np.isnan(fnr) else None,
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            })
        except Exception as exc:
            print(f"    [FAIL] {model_name}: {exc}")

    return results


# ── Markdown summary writer ───────────────────────────────────────────────────

def _write_markdown_summary(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines = [
        "# Ablation Study Summary",
        "",
        "> All results are from a synthetic dataset. Treat as pilot findings only.",
        "",
    ]

    def best(layer: str, ablation: str, metric: str = "f1") -> Optional[float]:
        sub = df[(df["layer"] == layer) & (df["ablation_name"] == ablation)]
        if sub.empty:
            return None
        v = sub[metric].max()
        return None if pd.isna(v) else float(v)

    def delta(layer: str, ablation: str, baseline: str = None) -> Optional[float]:
        if baseline is None:
            baselines = {"application": "all_features", "transport": "all_metadata", "dual": "all_dual"}
            baseline = baselines.get(layer, "all_features")
        b = best(layer, baseline)
        a = best(layer, ablation)
        if b is None or a is None:
            return None
        return round(a - b, 4)

    # ── Application layer ───────────────────────────────────────────────────
    lines += ["## Application Layer", ""]
    all_app = best("application", "all_features")
    no_kw   = best("application", "no_keyword_features")
    kw_only = best("application", "keyword_only")
    no_ln   = best("application", "no_length_features")
    stat    = best("application", "statistical_only")
    ent     = best("application", "entropy_length_only")

    def _fmt(v):
        return f"{v:.4f}" if v is not None else "N/A"

    lines.append(f"- All features F1           : {_fmt(all_app)}")
    lines.append(f"- No keyword features F1    : {_fmt(no_kw)}  (delta: {_fmt(delta('application', 'no_keyword_features'))})")
    lines.append(f"- Keyword-only F1           : {_fmt(kw_only)}")
    lines.append(f"- No length features F1     : {_fmt(no_ln)}  (delta: {_fmt(delta('application', 'no_length_features'))})")
    lines.append(f"- Statistical only F1       : {_fmt(stat)}")
    lines.append(f"- Entropy + length only F1  : {_fmt(ent)}")
    lines.append("")

    # Interpretation
    if all_app is not None and no_kw is not None:
        drop = all_app - no_kw
        if drop > 0.10:
            lines.append("**Finding:** Removing keyword features drops F1 by more than 0.10. "
                         "Keyword features are a significant driver of performance — "
                         "potentially a shortcut if hard negatives are insufficient.")
        elif drop < 0.02:
            lines.append("**Finding:** Removing keyword features has minimal impact (<0.02 F1 drop). "
                         "The model generalizes beyond keyword matching.")
        else:
            lines.append(f"**Finding:** Removing keyword features drops F1 by {drop:.4f}. "
                         "Keywords contribute but are not the sole driver.")

    if kw_only is not None and all_app is not None:
        kw_gap = all_app - kw_only
        lines.append(f"- Keyword-only achieves {_fmt(kw_only)} F1 (gap vs all features: {kw_gap:+.4f}).")
        if kw_only >= 0.90:
            lines.append("  WARNING: Keyword-only achieves high F1 — classifier may not be learning beyond keywords.")
    lines.append("")

    # ── Transport layer ─────────────────────────────────────────────────────
    lines += ["## Transport Layer", ""]
    all_tp  = best("transport", "all_metadata")
    no_sz   = best("transport", "no_payload_size")
    sz_only = best("transport", "size_only")
    no_tm   = best("transport", "no_timing")
    tm_only = best("transport", "timing_only")
    cnt_only = best("transport", "counters_only")

    lines.append(f"- All metadata F1      : {_fmt(all_tp)}")
    lines.append(f"- No payload size F1   : {_fmt(no_sz)}  (delta: {_fmt(delta('transport', 'no_payload_size', 'all_metadata'))})")
    lines.append(f"- Size only F1         : {_fmt(sz_only)}")
    lines.append(f"- No timing F1         : {_fmt(no_tm)}  (delta: {_fmt(delta('transport', 'no_timing', 'all_metadata'))})")
    lines.append(f"- Timing only F1       : {_fmt(tm_only)}")
    lines.append(f"- Counters only F1     : {_fmt(cnt_only)}")
    lines.append("")

    if all_tp is not None and no_sz is not None:
        drop_sz = all_tp - no_sz
        if drop_sz > 0.10:
            lines.append("**Finding:** Payload size is a major transport signal. "
                         "If benign and malicious messages differ strongly in size, "
                         "this may be a dataset artefact rather than a generalizable pattern.")
        elif drop_sz < 0.02:
            lines.append("**Finding:** Payload size has minimal individual impact. "
                         "The model relies on combined metadata patterns.")

    if sz_only is not None and all_tp is not None:
        lines.append(f"- Size-only achieves {_fmt(sz_only)} F1. "
                     "A high score here is a validity concern for RQ2.")
    lines.append("")

    # ── Dual layer ──────────────────────────────────────────────────────────
    lines += ["## Dual Layer", ""]
    all_dual = best("dual", "all_dual")
    app_only = best("dual", "application_only_from_dual")
    tp_only  = best("dual", "transport_only_from_dual")
    no_kw_d  = best("dual", "no_keyword_features")

    lines.append(f"- All dual features F1            : {_fmt(all_dual)}")
    lines.append(f"- Application-only from dual F1   : {_fmt(app_only)}")
    lines.append(f"- Transport-only from dual F1     : {_fmt(tp_only)}")
    lines.append(f"- No keyword features F1          : {_fmt(no_kw_d)}  "
                 f"(delta: {_fmt(delta('dual', 'no_keyword_features', 'all_dual'))})")
    lines.append("")

    if all_dual is not None and app_only is not None:
        gain = all_dual - app_only
        if gain > 0.02:
            lines.append(f"**Finding:** Dual layer improves over application-only by {gain:.4f} F1. "
                         "Transport metadata adds measurable value.")
        elif gain >= 0.0:
            lines.append(f"**Finding:** Dual layer matches or marginally exceeds application-only (+{gain:.4f} F1). "
                         "Transport features add minimal value in this dataset.")
        else:
            lines.append(f"**Finding:** Dual layer underperforms application-only by {abs(gain):.4f} F1. "
                         "Adding transport features introduces noise in this dataset.")
    lines.append("")

    # ── Overall caveats ─────────────────────────────────────────────────────
    lines += [
        "## Caveats and Limitations",
        "",
        "- All results are from a synthetic dataset. Shortcut risks are expected.",
        "- Perfect scores (F1=1.0) in ablations indicate template memorization.",
        "- Run with --hard-mode dataset for more reliable ablation results.",
        "- Ablation results do not imply causal feature importance.",
        "- Dropping features does not mean removing information — correlated features may compensate.",
        "",
    ]

    out_path = output_dir / "ablation_summary.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [OK] ablation_summary.md")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ablation studies for LLM WebSocket security detection.")
    p.add_argument("--dataset-dir", type=str, default=str(DATASET_DIR))
    p.add_argument("--output-dir",  type=str, default=str(OUTPUT_DIR))
    p.add_argument("--layers",      type=str, default="application,transport,dual")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--test-size",   type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = [l.strip() for l in args.layers.split(",")]

    print("=" * 60)
    print("  Ablation Studies")
    print("=" * 60)

    layer_paths = {
        "application": dataset_dir / "application_layer_dataset.csv",
        "transport":   dataset_dir / "transport_layer_dataset.csv",
        "dual":        dataset_dir / "dual_layer_dataset.csv",
    }

    models = _build_models(args.seed)
    all_results: List[Dict[str, Any]] = []

    for layer in layers:
        path = layer_paths.get(layer)
        if path is None:
            continue
        df = _load(path)
        if df is None:
            print(f"  [MISSING] {layer} dataset — skipping.")
            continue

        feat_cols = _feature_cols(df)
        specs = _ablation_specs(layer, feat_cols)

        print(f"\n  [{layer.upper()}]  {len(specs)} ablations x {len(models)} models")

        for abl_name, feat_list in specs.items():
            print(f"    {abl_name:<40} ({len([f for f in feat_list if f != '__empty__'])} features) ...", end=" ", flush=True)
            rows = _run_one(
                layer, abl_name, feat_list, df, models,
                test_size=args.test_size, seed=args.seed,
            )
            if rows:
                best_f1 = max(r["f1"] for r in rows)
                print(f"best F1={best_f1:.4f}")
                all_results.extend(rows)
            else:
                print("skipped")

    if not all_results:
        print("\n[ERROR] No ablation results produced.")
        sys.exit(1)

    df_out = pd.DataFrame(all_results)
    csv_path = output_dir / "ablation_results.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\n  [OK] ablation_results.csv ({len(df_out)} rows) -> {csv_path}")

    _write_markdown_summary(df_out, output_dir)

    # Console highlight
    print("\n" + "=" * 60)
    print("  ABLATION HIGHLIGHTS")
    print("=" * 60)
    baselines = {"application": "all_features", "transport": "all_metadata", "dual": "all_dual"}
    for layer in layers:
        sub = df_out[df_out["layer"] == layer]
        if sub.empty:
            continue
        bl_name = baselines.get(layer, "all_features")
        bl_row  = sub[sub["ablation_name"] == bl_name]
        if bl_row.empty:
            continue
        bl_f1 = bl_row["f1"].max()
        print(f"\n  [{layer.upper()}] Baseline ({bl_name}): F1={bl_f1:.4f}")
        # Show ablations sorted by impact
        summary = sub.groupby("ablation_name")["f1"].max().reset_index()
        summary["delta"] = summary["f1"] - bl_f1
        for _, row in summary.sort_values("delta").iterrows():
            if row["ablation_name"] == bl_name:
                continue
            print(f"    {row['ablation_name']:<40} F1={row['f1']:.4f}  (delta={row['delta']:+.4f})")

    print(f"\n  Results: {output_dir}")


if __name__ == "__main__":
    main()
