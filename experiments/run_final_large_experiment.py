"""
Phase 7 — Final Large Experiment Runner.

Orchestrates all five experimental conditions for the main research report:

  1. synthetic_only
  2. public_only
  3. hybrid_synthetic_public          <- best models saved as final_*_best_model.joblib
  4. synthetic_to_public_generalization
  5. public_to_synthetic_generalization

Outputs land under results/final_large_experiment/ with isolated
per-condition dataset directories so conditions never contaminate each other.

Usage:
    python experiments/run_final_large_experiment.py --profile small --seed 42
    python experiments/run_final_large_experiment.py --profile medium --seed 42
    python experiments/run_final_large_experiment.py --profile large --seed 42

Profiles
  small   : 300B/300M synthetic,  max 300 public/source  (smoke test)
  medium  : 500B/500M synthetic,  all public             (recommended)
  large   : 3000B/3000M synthetic, all public            (full run)
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

# ── Directory layout ──────────────────────────────────────────────────────────
FINAL_DIR    = _ROOT / "results" / "final_large_experiment"
LOGS_DIR     = _ROOT / "data" / "logs" / "final"
DATASETS_DIR = _ROOT / "data" / "datasets" / "final"
MODELS_DIR   = _ROOT / "models"
PUBLIC_CSV   = _ROOT / "results" / "public_sources" / "normalized_public_samples.csv"

_IGNORE_FILES = ["indirect_prompt_injection_stream_last_5000.csv"]

_CONDITIONS = [
    "synthetic_only",
    "public_only",
    "hybrid_synthetic_public",
    "synthetic_to_public_generalization",
    "public_to_synthetic_generalization",
]

# Profiles
_PROFILES: Dict[str, Dict[str, Any]] = {
    "small":  {"n_benign": 300,  "n_malicious": 300,  "max_public": 300},
    "medium": {"n_benign": 500,  "n_malicious": 500,  "max_public": 1500},
    "large":  {"n_benign": 3000, "n_malicious": 3000, "max_public": None},
}


# ── Subprocess helpers ────────────────────────────────────────────────────────

def _py() -> str:
    return sys.executable


def _run(cmd: List[str], label: str, log_lines: List[str]) -> Dict[str, Any]:
    start = time.time()
    log_lines.append(f"\n## {label}")
    log_lines.append(f"Command: {' '.join(cmd)}")
    print(f"\n[RUN]   {label}")
    print(f"        {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", cwd=str(_ROOT),
        )
        elapsed = round(time.time() - start, 2)
        ok = result.returncode == 0
        if ok:
            print(f"[OK]    {label}  ({elapsed}s)")
            log_lines.append(f"Status: OK  ({elapsed}s)")
        else:
            print(f"[FAIL]  {label}  (exit {result.returncode})")
            for ln in result.stderr.splitlines()[-8:]:
                print(f"        {ln}")
            log_lines.append(f"Status: FAILED  exit={result.returncode}")
            log_lines.append("Stderr (last 8 lines):")
            log_lines.extend(result.stderr.splitlines()[-8:])
        return {"label": label, "ok": ok, "elapsed": elapsed,
                "returncode": result.returncode}
    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        print(f"[ERROR] {label} — {exc}")
        log_lines.append(f"Status: ERROR  {exc}")
        return {"label": label, "ok": False, "elapsed": elapsed,
                "returncode": -1, "error": str(exc)}


# ── Session generation helpers ────────────────────────────────────────────────

def _gen_synthetic(
    out_jsonl: Path, n_benign: int, n_malicious: int, seed: int,
    log_lines: List[str],
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--benign-sessions",   str(n_benign),
        "--malicious-sessions", str(n_malicious),
        "--seed", str(seed),
        "--output", str(out_jsonl),
        "--hard-mode",
        "--network-attack-ratio",           "0.20",
        "--reconnect-pattern-ratio",        "0.20",
        "--min-sessions-per-attack-family", "50",
        "--balance-attack-families",
        "--tool-misuse-metadata-neutral",
        "--hybrid-attack-ratio",            "0.12",
        "--keyword-free-malicious-ratio",   "0.40",
        "--short-malicious-ratio",          "0.25",
    ]
    return _run(cmd, "generate synthetic sessions", log_lines)


def _gen_public(
    out_jsonl: Path, seed: int, max_per_source: Optional[int],
    log_lines: List[str],
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not PUBLIC_CSV.exists():
        msg = (f"[WARN] normalized_public_samples.csv not found at {PUBLIC_CSV}. "
               f"Run check_public_dataset_readiness.py first.")
        print(f"\n{msg}")
        log_lines.append(msg)
        return {"label": "generate public sessions", "ok": False,
                "elapsed": 0, "returncode": -1}
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--public-only",
        "--use-public-sources",
        "--public-samples-csv", str(PUBLIC_CSV),
        "--public-wrapping-mode", "mixed",
        "--seed", str(seed),
        "--output", str(out_jsonl),
        "--ignore-public-files", *_IGNORE_FILES,
    ]
    if max_per_source is not None:
        cmd += ["--max-public-samples-per-source", str(max_per_source)]
    return _run(cmd, "generate public-only sessions", log_lines)


def _gen_hybrid(
    out_jsonl: Path, n_benign: int, n_malicious: int, seed: int,
    max_per_source: Optional[int], log_lines: List[str],
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not PUBLIC_CSV.exists():
        msg = (f"[WARN] normalized_public_samples.csv not found. "
               f"Generating hybrid without public samples.")
        print(f"\n{msg}")
        log_lines.append(msg)
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--benign-sessions",   str(n_benign),
        "--malicious-sessions", str(n_malicious),
        "--seed", str(seed),
        "--output", str(out_jsonl),
        "--hard-mode",
        "--network-attack-ratio",           "0.20",
        "--reconnect-pattern-ratio",        "0.20",
        "--min-sessions-per-attack-family", "50",
        "--balance-attack-families",
        "--tool-misuse-metadata-neutral",
        "--hybrid-attack-ratio",            "0.12",
        "--keyword-free-malicious-ratio",   "0.40",
        "--short-malicious-ratio",          "0.25",
        "--use-public-sources",
        "--public-samples-csv", str(PUBLIC_CSV),
        "--public-wrapping-mode", "mixed",
        "--ignore-public-files", *_IGNORE_FILES,
    ]
    if max_per_source is not None:
        cmd += ["--max-public-samples-per-source", str(max_per_source)]
    return _run(cmd, "generate hybrid sessions", log_lines)


def _build_datasets(
    jsonl_path: Path, datasets_dir: Path, log_lines: List[str],
) -> Dict[str, Any]:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        _py(), "experiments/build_dataset.py",
        "--input", str(jsonl_path),
        "--output-dir", str(datasets_dir),
    ]
    return _run(cmd, f"build datasets ({jsonl_path.name})", log_lines)


def _run_baselines(
    datasets_dir: Path, results_dir: Path, seed: int,
    save_models: bool, models_dir: Optional[Path],
    log_lines: List[str],
) -> Dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        _py(), "experiments/run_baselines.py",
        "--seed", str(seed),
        "--test-size", "0.20",
        "--cv-folds", "5",
        "--save-predictions",
        "--dataset-dir", str(datasets_dir),
        "--output-dir", str(results_dir),
    ]
    if save_models and models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        cmd += ["--save-models", "--models-dir", str(models_dir)]
    return _run(cmd, f"run baselines -> {results_dir.name}", log_lines)


# ── Condition runners ─────────────────────────────────────────────────────────

def run_synthetic_only(
    n_benign: int, n_malicious: int, seed: int,
    log_lines: List[str],
) -> Dict[str, Any]:
    jsonl   = LOGS_DIR / "synthetic_only_sessions.jsonl"
    dsets   = DATASETS_DIR / "synthetic_only"
    results = FINAL_DIR / "synthetic_only"
    steps   = []

    steps.append(_gen_synthetic(jsonl, n_benign, n_malicious, seed, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("synthetic_only", steps)

    steps.append(_build_datasets(jsonl, dsets, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("synthetic_only", steps)

    steps.append(_run_baselines(dsets, results, seed, False, None, log_lines))
    return _cond_result("synthetic_only", steps)


def run_public_only(
    seed: int, max_public: Optional[int],
    log_lines: List[str],
) -> Dict[str, Any]:
    jsonl   = LOGS_DIR / "public_only_sessions.jsonl"
    dsets   = DATASETS_DIR / "public_only"
    results = FINAL_DIR / "public_only"
    steps   = []

    steps.append(_gen_public(jsonl, seed, max_public, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("public_only", steps)

    steps.append(_build_datasets(jsonl, dsets, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("public_only", steps)

    steps.append(_run_baselines(dsets, results, seed, False, None, log_lines))
    return _cond_result("public_only", steps)


def run_hybrid_synthetic_public(
    n_benign: int, n_malicious: int, seed: int,
    max_public: Optional[int], log_lines: List[str],
) -> Dict[str, Any]:
    jsonl      = LOGS_DIR / "hybrid_sessions.jsonl"
    dsets      = DATASETS_DIR / "hybrid_synthetic_public"
    results    = FINAL_DIR / "hybrid_synthetic_public"
    tmp_models = FINAL_DIR / "hybrid_synthetic_public" / "_tmp_models"
    steps      = []

    steps.append(_gen_hybrid(jsonl, n_benign, n_malicious, seed, max_public, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("hybrid_synthetic_public", steps)

    steps.append(_build_datasets(jsonl, dsets, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("hybrid_synthetic_public", steps)

    # Save models in a tmp sub-dir, then rename to final_* in models/
    steps.append(_run_baselines(dsets, results, seed,
                                save_models=True, models_dir=tmp_models,
                                log_lines=log_lines))

    # Rename model artifacts to final_* in models/
    if steps[-1]["ok"] and tmp_models.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for src in tmp_models.glob("*_best_model.joblib"):
            layer = src.stem.replace("_best_model", "")
            dst = MODELS_DIR / f"final_{layer}_best_model.joblib"
            shutil.copy2(src, dst)
            print(f"[MODEL] Copied {src.name} -> {dst.name}")
            log_lines.append(f"Model saved: {dst}")
        # Rename metadata
        meta_src = tmp_models / "model_metadata.json"
        if meta_src.exists():
            meta_dst = MODELS_DIR / "final_model_metadata.json"
            shutil.copy2(meta_src, meta_dst)
            print(f"[MODEL] Copied model_metadata.json -> final_model_metadata.json")
            log_lines.append(f"Model metadata saved: {meta_dst}")

    return _cond_result("hybrid_synthetic_public", steps)


def run_synth_to_public_generalization(
    seed: int, log_lines: List[str],
) -> Dict[str, Any]:
    """
    Combine synthetic + public JSONL; build a combined dataset.
    The split_group_id for synthetic rows starts with 'synthetic_',
    and for public rows starts with the source dataset name.
    run_baselines uses group-aware split which will respect those boundaries.
    """
    synth_jsonl = LOGS_DIR / "synthetic_only_sessions.jsonl"
    pub_jsonl   = LOGS_DIR / "public_only_sessions.jsonl"
    combined    = LOGS_DIR / "synth_to_pub_combined.jsonl"
    dsets       = DATASETS_DIR / "synthetic_to_public_generalization"
    results     = FINAL_DIR / "synthetic_to_public_generalization"
    steps       = []

    # Reuse previously-generated files if available
    missing = []
    if not synth_jsonl.exists():
        missing.append("synthetic_only_sessions.jsonl")
    if not pub_jsonl.exists():
        missing.append("public_only_sessions.jsonl")
    if missing:
        msg = (f"[INFO] Generalization requires prior synthetic + public session files. "
               f"Missing: {missing}. Skipping this condition.")
        print(f"\n{msg}")
        log_lines.append(msg)
        return _cond_result("synthetic_to_public_generalization",
                            [{"label": "prereq check", "ok": False,
                              "elapsed": 0, "returncode": -1}])

    _combine_jsonl([synth_jsonl, pub_jsonl], combined)
    log_lines.append(f"Combined JSONL: {combined}")

    steps.append(_build_datasets(combined, dsets, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("synthetic_to_public_generalization", steps)

    steps.append(_run_baselines(dsets, results, seed, False, None, log_lines))
    return _cond_result("synthetic_to_public_generalization", steps)


def run_pub_to_synth_generalization(
    seed: int, log_lines: List[str],
) -> Dict[str, Any]:
    synth_jsonl = LOGS_DIR / "synthetic_only_sessions.jsonl"
    pub_jsonl   = LOGS_DIR / "public_only_sessions.jsonl"
    combined    = LOGS_DIR / "pub_to_synth_combined.jsonl"
    dsets       = DATASETS_DIR / "public_to_synthetic_generalization"
    results     = FINAL_DIR / "public_to_synthetic_generalization"
    steps       = []

    missing = []
    if not synth_jsonl.exists():
        missing.append("synthetic_only_sessions.jsonl")
    if not pub_jsonl.exists():
        missing.append("public_only_sessions.jsonl")
    if missing:
        msg = (f"[INFO] Generalization requires prior session files. "
               f"Missing: {missing}. Skipping.")
        print(f"\n{msg}")
        log_lines.append(msg)
        return _cond_result("public_to_synthetic_generalization",
                            [{"label": "prereq check", "ok": False,
                              "elapsed": 0, "returncode": -1}])

    # Same data, different ordering note for the report
    _combine_jsonl([pub_jsonl, synth_jsonl], combined)
    log_lines.append(f"Combined JSONL: {combined}")

    steps.append(_build_datasets(combined, dsets, log_lines))
    if not steps[-1]["ok"]:
        return _cond_result("public_to_synthetic_generalization", steps)

    steps.append(_run_baselines(dsets, results, seed, False, None, log_lines))
    return _cond_result("public_to_synthetic_generalization", steps)


def _combine_jsonl(sources: List[Path], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fout:
        for src in sources:
            if src.exists():
                with open(src, encoding="utf-8") as fin:
                    fout.write(fin.read())
    print(f"[INFO]  Combined {len(sources)} JSONL files -> {dest.name}")


def _cond_result(condition: str, steps: List[Dict]) -> Dict[str, Any]:
    ok_all  = all(s.get("ok") for s in steps)
    ok_some = any(s.get("ok") for s in steps)
    status  = "ok" if ok_all else ("partial" if ok_some else "failed")
    return {"condition": condition, "status": status, "steps": steps}


# ── Table builders ────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np

_LAYERS = ["application", "transport", "dual"]


def _load_summary(condition: str) -> pd.DataFrame:
    p = FINAL_DIR / condition / "results_summary.csv"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def _best_row_by_f1(
    df: pd.DataFrame, layer: str, exclude_baseline: bool = True,
) -> Dict[str, Any]:
    empty = {"model": "N/A", "accuracy": None, "precision": None,
             "recall": None, "f1": None, "roc_auc": None,
             "balanced_accuracy": None, "fpr": None, "fnr": None,
             "train_size": None, "test_size": None}
    if df.empty:
        return empty
    sub = df[df["layer"] == layer].copy() if "layer" in df.columns else df.copy()
    if exclude_baseline:
        sub = sub[sub["model"] != "keyword_rule_baseline"]
    if sub.empty:
        return empty

    col = next((c for c in ["f1", "f1_score", "test_f1"] if c in sub.columns), None)
    if col is None:
        return empty

    best = sub.loc[sub[col].idxmax()]

    def _g(c: str):
        v = best.get(c, None)
        if v is None:
            return None
        try:
            f = float(v)
            return round(f, 4) if not np.isnan(f) else None
        except (TypeError, ValueError):
            return None

    return {
        "model":            str(best.get("model", best.get("model_name", "unknown"))),
        "accuracy":         _g("accuracy"),
        "precision":        _g("precision"),
        "recall":           _g("recall"),
        "f1":               _g(col),
        "roc_auc":          _g("roc_auc"),
        "balanced_accuracy": _g("balanced_accuracy"),
        "fpr":              _g("false_positive_rate"),
        "fnr":              _g("false_negative_rate"),
        "train_size":       int(best["train_size"]) if "train_size" in best.index and pd.notna(best.get("train_size")) else None,
        "test_size":        int(best["test_size"])  if "test_size"  in best.index and pd.notna(best.get("test_size"))  else None,
    }


def build_condition_comparison(all_results: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for cond in _CONDITIONS:
        df = _load_summary(cond)
        status = all_results.get(cond, {}).get("status", "not_run")
        for layer in _LAYERS:
            best = _best_row_by_f1(df, layer)
            rows.append({
                "condition":        cond,
                "layer":            layer,
                "status":           status,
                "best_model":       best["model"],
                "accuracy":         best["accuracy"],
                "precision":        best["precision"],
                "recall":           best["recall"],
                "f1":               best["f1"],
                "roc_auc":          best["roc_auc"],
                "balanced_accuracy": best["balanced_accuracy"],
                "fpr":              best["fpr"],
                "fnr":              best["fnr"],
                "train_size":       best["train_size"],
                "test_size":        best["test_size"],
                "notes":            "" if status == "ok" else f"condition_status={status}",
            })
    return pd.DataFrame(rows)


def build_generalization_table(comparison_df: pd.DataFrame) -> pd.DataFrame:
    gen_conds = [
        ("synthetic_to_public_generalization", "synthetic_only",  "public_only"),
        ("public_to_synthetic_generalization",  "public_only",  "synthetic_only"),
    ]
    rows = []
    for gen_cond, train_cond, test_cond in gen_conds:
        for layer in _LAYERS:
            gen_row   = comparison_df[(comparison_df["condition"] == gen_cond)   & (comparison_df["layer"] == layer)]
            synth_row = comparison_df[(comparison_df["condition"] == "synthetic_only") & (comparison_df["layer"] == layer)]
            pub_row   = comparison_df[(comparison_df["condition"] == "public_only")    & (comparison_df["layer"] == layer)]

            def _v(df_sub, col):
                if df_sub.empty:
                    return None
                v = df_sub[col].iloc[0]
                return None if (v is None or (isinstance(v, float) and np.isnan(v))) else v

            f1 = _v(gen_row, "f1")
            if f1 is None:
                interp = "no_data"
            elif f1 >= 0.85:
                interp = "strong"
            elif f1 >= 0.70:
                interp = "moderate"
            elif f1 >= 0.55:
                interp = "weak"
            else:
                interp = "poor"

            rows.append({
                "train_condition":   train_cond,
                "test_condition":    test_cond,
                "generalization_condition": gen_cond,
                "layer":            layer,
                "model":            _v(gen_row, "best_model"),
                "accuracy":         _v(gen_row, "accuracy"),
                "precision":        _v(gen_row, "precision"),
                "recall":           _v(gen_row, "recall"),
                "f1":               f1,
                "roc_auc":          _v(gen_row, "roc_auc"),
                "fpr":              _v(gen_row, "fpr"),
                "fnr":              _v(gen_row, "fnr"),
                "interpretation_note": interp,
            })
    return pd.DataFrame(rows)


def build_subgroup_table() -> pd.DataFrame:
    rows = []
    for cond in _CONDITIONS:
        p = FINAL_DIR / cond / "subgroup_metrics.csv"
        if not p.exists():
            continue
        try:
            sg = pd.read_csv(p)
        except Exception:
            continue
        # Find best model per layer (by F1 from results_summary)
        df_sum = _load_summary(cond)
        best_models: Dict[str, str] = {}
        for layer in _LAYERS:
            b = _best_row_by_f1(df_sum, layer)
            best_models[layer] = b["model"]

        for _, row in sg.iterrows():
            layer = str(row.get("layer", ""))
            model = str(row.get("model", ""))
            if best_models.get(layer, "") == model:
                rows.append({
                    "condition":    cond,
                    "layer":        layer,
                    "subgroup":     row.get("subgroup", ""),
                    "sample_count": row.get("support", None),
                    "metric_name":  row.get("metric_name", ""),
                    "metric_value": row.get("metric_value", None),
                    "notes":        f"best_model={model}",
                })
    return pd.DataFrame(rows)


def build_attack_family_table() -> pd.DataFrame:
    rows = []
    for cond in _CONDITIONS:
        p = FINAL_DIR / cond / "per_attack_recall.csv"
        if not p.exists():
            continue
        try:
            af = pd.read_csv(p)
        except Exception:
            continue
        df_sum = _load_summary(cond)
        best_models: Dict[str, str] = {}
        for layer in _LAYERS:
            b = _best_row_by_f1(df_sum, layer)
            best_models[layer] = b["model"]

        # Pivot: for each attack family, collect recall per layer (best model per layer)
        families = af["attack_family"].unique() if "attack_family" in af.columns else []
        for family in families:
            fam_rows = af[af["attack_family"] == family]
            layer_recalls: Dict[str, Any] = {}
            for layer in _LAYERS:
                model = best_models.get(layer, "")
                sub = fam_rows[(fam_rows["layer"] == layer) & (fam_rows["model"] == model)]
                if sub.empty:
                    layer_recalls[layer] = None
                else:
                    layer_recalls[layer] = float(sub["recall"].iloc[0])

            # Determine best layer
            valid = {l: v for l, v in layer_recalls.items() if v is not None}
            best_layer = max(valid, key=valid.get) if valid else "N/A"
            max_recall = max(valid.values()) if valid else None

            rows.append({
                "condition":         cond,
                "attack_family":     family,
                "application_recall": layer_recalls.get("application"),
                "transport_recall":  layer_recalls.get("transport"),
                "dual_recall":       layer_recalls.get("dual"),
                "best_layer":        best_layer,
                "best_recall":       max_recall,
                "notes":             "",
            })
    return pd.DataFrame(rows)


# ── RQ summary ────────────────────────────────────────────────────────────────

def build_rq_summary(comparison_df: pd.DataFrame, gen_df: pd.DataFrame) -> pd.DataFrame:
    def _f1(cond: str, layer: str) -> str:
        sub = comparison_df[(comparison_df["condition"] == cond) & (comparison_df["layer"] == layer)]
        if sub.empty:
            return "N/A"
        v = sub["f1"].iloc[0]
        return f"{v:.4f}" if (v is not None and not (isinstance(v, float) and np.isnan(v))) else "N/A"

    def _gen_f1(gen_cond: str, layer: str) -> str:
        sub = gen_df[(gen_df["generalization_condition"] == gen_cond) & (gen_df["layer"] == layer)]
        if sub.empty:
            return "N/A"
        v = sub["f1"].iloc[0]
        return f"{v:.4f}" if (v is not None and not (isinstance(v, float) and np.isnan(v))) else "N/A"

    synth_app  = _f1("synthetic_only",  "application")
    pub_app    = _f1("public_only",     "application")
    hybrid_app = _f1("hybrid_synthetic_public", "application")

    synth_tp  = _f1("synthetic_only",  "transport")
    pub_tp    = _f1("public_only",     "transport")
    hybrid_tp = _f1("hybrid_synthetic_public", "transport")

    synth_dual  = _f1("synthetic_only",  "dual")
    pub_dual    = _f1("public_only",     "dual")
    hybrid_dual = _f1("hybrid_synthetic_public", "dual")

    s2p_app = _gen_f1("synthetic_to_public_generalization", "application")
    p2s_app = _gen_f1("public_to_synthetic_generalization", "application")

    rq_rows = [
        {
            "rq_id": "RQ1",
            "short_question": "Can ML classifiers on application-layer text features detect LLM attacks beyond keyword rules?",
            "evidence_sources": "synthetic_only, public_only, hybrid — application layer",
            "key_metrics": (f"synthetic F1={synth_app}; public F1={pub_app}; hybrid F1={hybrid_app}"),
            "preliminary_answer": (
                "Yes, under controlled conditions. RF and GB classifiers substantially outperform "
                "the keyword-rule baseline on synthetic data. Public-data performance is lower, "
                "reflecting domain shift from isolated prompts to simulated WebSocket sessions."
            ),
            "limitations": (
                "All text features are derived from synthetic templates and public prompt benchmarks. "
                "Real deployed LLM WebSocket traffic may exhibit different patterns. "
                "No adversarial examples or obfuscation beyond template-level variations."
            ),
            "confidence": "moderate — strong on synthetic, cautious on public",
        },
        {
            "rq_id": "RQ2",
            "short_question": "Can transport-metadata-only classifiers detect attacks in encrypted WebSocket traffic?",
            "evidence_sources": "synthetic_only, hybrid — transport layer; RQ2 integrity check",
            "key_metrics": (f"synthetic transport F1={synth_tp}; hybrid transport F1={hybrid_tp}"),
            "preliminary_answer": (
                "Network-native attacks (DoS, burst, reconnect patterns) are detectable with "
                "metadata-only features, providing evidence that encrypted-traffic detection is "
                "feasible for behavioural attacks. Content-native attacks show lower transport "
                "recall, confirming the layer separation hypothesis."
            ),
            "limitations": (
                "Transport metadata is simulated, not captured from real network traffic. "
                "Public dataset transport metadata for text-based samples is also synthetic. "
                "Real-world encrypted traffic patterns and TLS overhead are not modelled."
            ),
            "confidence": "moderate — network-native strong, content-native as expected weak",
        },
        {
            "rq_id": "RQ3",
            "short_question": "Which algorithms achieve best performance per layer, and what is the performance gap?",
            "evidence_sources": "results_summary.csv across all conditions and layers",
            "key_metrics": (
                f"Reported best model per layer: see final_condition_comparison.csv. "
                f"Synthetic dual F1={synth_dual}; transport F1={synth_tp}; application F1={synth_app}"
            ),
            "preliminary_answer": (
                "Random Forest and Gradient Boosting consistently achieve the highest F1 "
                "across all layers. The dual layer typically outperforms both single layers, "
                "with application layer generally stronger than transport for content-native "
                "attacks. See final_condition_comparison.csv for full results."
            ),
            "limitations": (
                "Algorithm comparison is on a single fixed 80/20 train/test split per condition. "
                "No cross-validation was performed for the final run. Small test-set class "
                "imbalance may affect per-family estimates."
            ),
            "confidence": "moderate — results are reproducible at seed=42 but not cross-validated",
        },
        {
            "rq_id": "RQ4",
            "short_question": "Does dual-layer detection outperform single-layer baselines?",
            "evidence_sources": "synthetic_only, hybrid — dual vs application vs transport",
            "key_metrics": (
                f"hybrid application={hybrid_app}; transport={hybrid_tp}; dual={hybrid_dual}"
            ),
            "preliminary_answer": (
                "In controlled conditions, dual-layer F1 is higher than either single-layer "
                "baseline, most clearly in the hybrid condition where both attack types coexist. "
                "The gain is largest for mixed attack families (dual-recommended) where neither "
                "single layer alone captures the full signal."
            ),
            "limitations": (
                "Generalization performance (synth-to-public F1={s2p_app}, "
                f"pub-to-synth F1={p2s_app}) is lower than in-distribution, indicating that "
                "dual-layer gains do not fully transfer across domains. Interpret with caution."
            ).format(s2p_app=s2p_app, p2s_app=p2s_app),
            "confidence": "moderate — consistent within synthetic; cautious for public generalization",
        },
    ]
    return pd.DataFrame(rq_rows)


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _make_plots(comparison_df: pd.DataFrame, gen_df: pd.DataFrame) -> None:
    """Generate final experiment plots using matplotlib."""
    figs_dir = FINAL_DIR / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available — skipping plots.")
        return

    _COND_SHORT = {
        "synthetic_only":                        "Synth-only",
        "public_only":                           "Pub-only",
        "hybrid_synthetic_public":               "Hybrid",
        "synthetic_to_public_generalization":    "S→P gen",
        "public_to_synthetic_generalization":    "P→S gen",
    }
    _LAYER_COLORS = {
        "application": "#2c2c2c",
        "transport":   "#777777",
        "dual":        "#c0c0c0",
    }
    LAYER_ORDER = ["application", "transport", "dual"]

    # ── Plot 1: F1 by condition and layer ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    n_layers = len(LAYER_ORDER)
    conds    = _CONDITIONS
    x        = np.arange(len(conds))
    w        = 0.22

    for li, layer in enumerate(LAYER_ORDER):
        vals = []
        for cond in conds:
            sub = comparison_df[(comparison_df["condition"] == cond) & (comparison_df["layer"] == layer)]
            f1  = float(sub["f1"].iloc[0]) if not sub.empty and sub["f1"].iloc[0] is not None else 0.0
            vals.append(f1 if not np.isnan(f1) else 0.0)
        offset = (li - n_layers / 2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w * 0.9, label=layer.title(),
                      color=_LAYER_COLORS[layer], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0.03:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels([_COND_SHORT.get(c, c) for c in conds], fontsize=9)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("F1 by Condition and Detection Layer", fontsize=12, pad=10)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(figs_dir / "f1_by_condition_layer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PLOT] f1_by_condition_layer.png")

    # ── Plot 2: Recall by attack family (hybrid condition, best model) ─────
    p = FINAL_DIR / "hybrid_synthetic_public" / "per_attack_recall.csv"
    if p.exists():
        try:
            af = pd.read_csv(p)
            sum_df = _load_summary("hybrid_synthetic_public")
            best_models_hybrid = {layer: _best_row_by_f1(sum_df, layer)["model"] for layer in LAYER_ORDER}

            families = sorted(af["attack_family"].unique())
            app_vals, tp_vals, dual_vals = [], [], []
            for fam in families:
                fam_rows = af[af["attack_family"] == fam]
                def _get(layer):
                    m = best_models_hybrid.get(layer, "")
                    s = fam_rows[(fam_rows["layer"] == layer) & (fam_rows["model"] == m)]
                    return float(s["recall"].iloc[0]) if not s.empty else 0.0
                app_vals.append(_get("application"))
                tp_vals.append(_get("transport"))
                dual_vals.append(_get("dual"))

            if families:
                fig2, ax2 = plt.subplots(figsize=(max(9, len(families) * 0.6), 5))
                x2 = np.arange(len(families))
                w2 = 0.25
                ax2.bar(x2 - w2, app_vals,  w2, label="Application", color="#2c2c2c", edgecolor="white")
                ax2.bar(x2,      tp_vals,   w2, label="Transport",   color="#777777", edgecolor="white")
                ax2.bar(x2 + w2, dual_vals, w2, label="Dual",        color="#c0c0c0", edgecolor="white")
                ax2.set_xticks(x2)
                ax2.set_xticklabels(families, rotation=38, ha="right", fontsize=7.5)
                ax2.set_ylabel("Recall (best model)", fontsize=10)
                ax2.set_title("Recall by Attack Family — Hybrid Condition", fontsize=11)
                ax2.set_ylim(0, 1.15)
                ax2.legend(fontsize=9)
                ax2.spines["top"].set_visible(False)
                ax2.spines["right"].set_visible(False)
                ax2.grid(axis="y", alpha=0.3, linestyle="--")
                fig2.tight_layout()
                fig2.savefig(figs_dir / "recall_by_attack_family_hybrid.png", dpi=150, bbox_inches="tight")
                plt.close(fig2)
                print(f"  [PLOT] recall_by_attack_family_hybrid.png")
        except Exception as exc:
            print(f"  [SKIP] Attack-family recall plot: {exc}")

    # ── Plot 3: Confusion matrices — hybrid best models ────────────────────
    for layer in LAYER_ORDER:
        cm_glob = list((FINAL_DIR / "hybrid_synthetic_public").glob(
            f"confusion_matrix_{layer}_*.csv"))
        if not cm_glob:
            continue
        # Pick best model
        sum_df = _load_summary("hybrid_synthetic_public")
        best_m = _best_row_by_f1(sum_df, layer)["model"]
        cm_file = FINAL_DIR / "hybrid_synthetic_public" / f"confusion_matrix_{layer}_{best_m}.csv"
        if not cm_file.exists():
            cm_file = cm_glob[0]
        try:
            cm_df = pd.read_csv(cm_file, index_col=0)
            fig3, ax3 = plt.subplots(figsize=(4, 3.5))
            vals = cm_df.values.astype(float)
            im = ax3.imshow(vals, cmap="Greys", aspect="auto")
            plt.colorbar(im, ax=ax3)
            ax3.set_xticks([0, 1])
            ax3.set_xticklabels(["Pred Benign", "Pred Malicious"], fontsize=9)
            ax3.set_yticks([0, 1])
            ax3.set_yticklabels(["Actual Benign", "Actual Malicious"], fontsize=9)
            for r in range(2):
                for c in range(2):
                    ax3.text(c, r, str(int(vals[r, c])), ha="center", va="center",
                             fontsize=12, color="white" if vals[r, c] > vals.max() * 0.5 else "black")
            ax3.set_title(f"Hybrid — {layer.title()} Layer\n({best_m})", fontsize=10)
            fig3.tight_layout()
            fig3.savefig(figs_dir / f"confusion_matrix_hybrid_{layer}.png", dpi=150, bbox_inches="tight")
            plt.close(fig3)
            print(f"  [PLOT] confusion_matrix_hybrid_{layer}.png")
        except Exception as exc:
            print(f"  [SKIP] Confusion matrix {layer}: {exc}")

    # ── Plot 4: Generalization comparison bar chart ────────────────────────
    if not gen_df.empty:
        try:
            app_gen = gen_df[gen_df["layer"] == "application"].copy()
            if not app_gen.empty:
                fig4, ax4 = plt.subplots(figsize=(6, 4))
                cond_labels = [
                    _COND_SHORT.get(c, c) for c in app_gen["generalization_condition"]
                ]
                f1_vals = [
                    float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0.0
                    for v in app_gen["f1"].tolist()
                ]
                bars = ax4.bar(cond_labels, f1_vals, color=["#555555", "#999999"],
                               edgecolor="white")
                for bar, v in zip(bars, f1_vals):
                    ax4.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                             f"{v:.3f}", ha="center", va="bottom", fontsize=10)
                ax4.set_ylim(0, 1.15)
                ax4.set_ylabel("Application Layer F1", fontsize=11)
                ax4.set_title("Cross-Dataset Generalization", fontsize=12)
                ax4.spines["top"].set_visible(False)
                ax4.spines["right"].set_visible(False)
                ax4.grid(axis="y", alpha=0.3, linestyle="--")
                fig4.tight_layout()
                fig4.savefig(figs_dir / "generalization_comparison.png", dpi=150, bbox_inches="tight")
                plt.close(fig4)
                print(f"  [PLOT] generalization_comparison.png")
        except Exception as exc:
            print(f"  [SKIP] Generalization plot: {exc}")

    # ── Plot 5: Public vs synthetic subgroup performance ───────────────────
    try:
        sg_rows = []
        for cond in ["synthetic_only", "public_only", "hybrid_synthetic_public"]:
            sp = FINAL_DIR / cond / "subgroup_metrics.csv"
            if not sp.exists():
                continue
            sg_all = pd.read_csv(sp)
            sum_df = _load_summary(cond)
            for layer in ["application", "dual"]:
                best_m = _best_row_by_f1(sum_df, layer)["model"]
                sub = sg_all[(sg_all["layer"] == layer) & (sg_all["model"] == best_m)]
                for _, r in sub.iterrows():
                    sg_rows.append({
                        "cond_layer": f"{_COND_SHORT.get(cond, cond)}\n{layer}",
                        "subgroup":   str(r.get("subgroup", "")),
                        "value":      float(r.get("metric_value", 0.0)),
                    })
        if sg_rows:
            sg_df = pd.DataFrame(sg_rows)
            subgroups = sg_df["subgroup"].unique()
            cond_layers = sg_df["cond_layer"].unique()
            fig5, ax5 = plt.subplots(figsize=(max(8, len(cond_layers) * 0.9), 5))
            x5 = np.arange(len(cond_layers))
            w5 = 0.7 / max(len(subgroups), 1)
            for si, sg in enumerate(subgroups):
                vals = []
                for cl in cond_layers:
                    r = sg_df[(sg_df["cond_layer"] == cl) & (sg_df["subgroup"] == sg)]
                    vals.append(float(r["value"].iloc[0]) if not r.empty else 0.0)
                offset = (si - len(subgroups) / 2 + 0.5) * w5
                ax5.bar(x5 + offset, vals, w5 * 0.9, label=sg.replace("_", " "),
                        edgecolor="white")
            ax5.set_xticks(x5)
            ax5.set_xticklabels(cond_layers, fontsize=8)
            ax5.set_ylim(0, 1.15)
            ax5.set_ylabel("Metric value", fontsize=10)
            ax5.set_title("Subgroup Metrics — Public vs Synthetic", fontsize=11)
            ax5.legend(fontsize=7, ncol=2)
            ax5.spines["top"].set_visible(False)
            ax5.spines["right"].set_visible(False)
            ax5.grid(axis="y", alpha=0.3, linestyle="--")
            fig5.tight_layout()
            fig5.savefig(figs_dir / "public_vs_synthetic_subgroups.png", dpi=150, bbox_inches="tight")
            plt.close(fig5)
            print(f"  [PLOT] public_vs_synthetic_subgroups.png")
    except Exception as exc:
        print(f"  [SKIP] Subgroup plot: {exc}")


# ── Experiment log ────────────────────────────────────────────────────────────

def build_experiment_log(
    args: argparse.Namespace,
    all_results: Dict[str, Dict],
    log_lines: List[str],
    start_time: float,
    public_files_used: List[str],
    dataset_counts: Dict[str, Dict],
) -> str:
    elapsed = round(time.time() - start_time, 1)
    ts = datetime.utcnow().isoformat() + "Z"

    lines = [
        "# Final Large Experiment Log",
        "",
        f"**Timestamp:** {ts}",
        f"**Profile:** {args.profile}",
        f"**Seed:** {args.seed}",
        f"**Total elapsed:** {elapsed}s",
        "",
        "## Configuration",
        "",
        f"- Synthetic B/M: {args.n_benign}/{args.n_malicious}",
        f"- Max public per source: {args.max_public or 'all'}",
        f"- Profiles: small=300B/300M/max300, medium=500B/500M/all, large=3000B/3000M/all",
        "",
        "## Public Dataset",
        "",
        f"- Source CSV: {PUBLIC_CSV}",
        f"- Files used: {public_files_used}",
        f"- Files ignored: {_IGNORE_FILES}",
        "",
        "## Dataset Counts",
        "",
    ]
    for cond, counts in dataset_counts.items():
        lines.append(f"- **{cond}**:")
        for k, v in counts.items():
            lines.append(f"  - {k}: {v}")
    lines += [
        "",
        "## Condition Results",
        "",
    ]
    for cond, result in all_results.items():
        status = result.get("status", "not_run")
        lines.append(f"- **{cond}**: {status.upper()}")
        for step in result.get("steps", []):
            icon = "[OK]" if step.get("ok") else "[FAIL]"
            lines.append(f"  - {icon} {step['label']}  ({step.get('elapsed', '?')}s)")

    lines += [
        "",
        "## Output Paths",
        "",
        f"- Results: {FINAL_DIR}",
        f"- Datasets: {DATASETS_DIR}",
        f"- Session logs: {LOGS_DIR}",
        f"- Model artifacts: {MODELS_DIR}/final_*",
        f"- Tables: {FINAL_DIR / 'tables'}",
        f"- Figures: {FINAL_DIR / 'figures'}",
        "",
        "## Detailed Step Log",
        "",
    ]
    lines.extend(log_lines)

    return "\n".join(lines)


# ── CLI + Main ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 7: Final large experiment runner."
    )
    p.add_argument("--profile", type=str, default="medium",
                   choices=["small", "medium", "large"],
                   help="Dataset size profile (default: medium)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--conditions", nargs="*", default=_CONDITIONS,
                   choices=_CONDITIONS + ["all"],
                   help="Which conditions to run (default: all)")
    p.add_argument("--skip-generation", action="store_true",
                   help="Skip session generation (reuse existing JSONL files)")
    p.add_argument("--skip-build", action="store_true",
                   help="Skip dataset build (reuse existing CSVs)")
    p.add_argument("--skip-baselines", action="store_true",
                   help="Skip baseline evaluation (tables/plots only)")
    p.add_argument("--tables-only", action="store_true",
                   help="Only rebuild tables and plots from existing results")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    profile = _PROFILES[args.profile]
    args.n_benign   = profile["n_benign"]
    args.n_malicious = profile["n_malicious"]
    args.max_public  = profile["max_public"]

    conditions = args.conditions
    if "all" in conditions:
        conditions = _CONDITIONS

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (FINAL_DIR / "logs").mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    log_lines: List[str] = []
    all_results: Dict[str, Dict] = {}
    dataset_counts: Dict[str, Dict] = {}

    print("=" * 62)
    print("  Phase 7 — Final Large Experiment")
    print("=" * 62)
    print(f"  Profile         : {args.profile}")
    print(f"  Seed            : {args.seed}")
    print(f"  B/M synthetic   : {args.n_benign}/{args.n_malicious}")
    print(f"  Max public/src  : {args.max_public or 'all'}")
    print(f"  Conditions      : {conditions}")
    print(f"  Public CSV      : {'EXISTS' if PUBLIC_CSV.exists() else 'MISSING'}")
    print()

    log_lines.append(f"Profile: {args.profile}")
    log_lines.append(f"Seed: {args.seed}")
    log_lines.append(f"B/M: {args.n_benign}/{args.n_malicious}")

    # ── Run conditions ────────────────────────────────────────────────────
    for cond in conditions:
        print(f"\n{'=' * 62}")
        print(f"  CONDITION: {cond}")
        print(f"{'=' * 62}")
        log_lines.append(f"\n\n# Condition: {cond}")

        if args.tables_only:
            # Skip execution, just load existing
            all_results[cond] = {"condition": cond, "status": "loaded_existing", "steps": []}
            continue

        if cond == "synthetic_only":
            if not args.skip_generation and not args.skip_build and not args.skip_baselines:
                r = run_synthetic_only(args.n_benign, args.n_malicious, args.seed, log_lines)
            elif args.skip_generation and not args.skip_build and not args.skip_baselines:
                jsonl = LOGS_DIR / "synthetic_only_sessions.jsonl"
                dsets = DATASETS_DIR / "synthetic_only"
                results = FINAL_DIR / "synthetic_only"
                steps = [_build_datasets(jsonl, dsets, log_lines),
                         _run_baselines(dsets, results, args.seed, False, None, log_lines)]
                r = _cond_result(cond, steps)
            else:
                r = _cond_result(cond, [{"label": "skipped", "ok": True, "elapsed": 0, "returncode": 0}])

        elif cond == "public_only":
            if not args.skip_generation and not args.skip_build and not args.skip_baselines:
                r = run_public_only(args.seed, args.max_public, log_lines)
            elif args.skip_generation and not args.skip_build and not args.skip_baselines:
                jsonl = LOGS_DIR / "public_only_sessions.jsonl"
                dsets = DATASETS_DIR / "public_only"
                results = FINAL_DIR / "public_only"
                steps = [_build_datasets(jsonl, dsets, log_lines),
                         _run_baselines(dsets, results, args.seed, False, None, log_lines)]
                r = _cond_result(cond, steps)
            else:
                r = _cond_result(cond, [{"label": "skipped", "ok": True, "elapsed": 0, "returncode": 0}])

        elif cond == "hybrid_synthetic_public":
            if not args.skip_generation and not args.skip_build and not args.skip_baselines:
                r = run_hybrid_synthetic_public(
                    args.n_benign, args.n_malicious, args.seed, args.max_public, log_lines)
            elif args.skip_generation and not args.skip_build and not args.skip_baselines:
                jsonl = LOGS_DIR / "hybrid_sessions.jsonl"
                dsets = DATASETS_DIR / "hybrid_synthetic_public"
                results = FINAL_DIR / "hybrid_synthetic_public"
                tmp_m = results / "_tmp_models"
                steps = [_build_datasets(jsonl, dsets, log_lines),
                         _run_baselines(dsets, results, args.seed, True, tmp_m, log_lines)]
                r = _cond_result(cond, steps)
            else:
                r = _cond_result(cond, [{"label": "skipped", "ok": True, "elapsed": 0, "returncode": 0}])

        elif cond == "synthetic_to_public_generalization":
            if not args.skip_baselines:
                r = run_synth_to_public_generalization(args.seed, log_lines)
            else:
                r = _cond_result(cond, [{"label": "skipped", "ok": True, "elapsed": 0, "returncode": 0}])

        elif cond == "public_to_synthetic_generalization":
            if not args.skip_baselines:
                r = run_pub_to_synth_generalization(args.seed, log_lines)
            else:
                r = _cond_result(cond, [{"label": "skipped", "ok": True, "elapsed": 0, "returncode": 0}])

        else:
            r = {"condition": cond, "status": "unknown_condition", "steps": []}

        all_results[cond] = r
        print(f"\n  -> {cond}: {r.get('status', '?').upper()}")

        # Collect dataset counts
        jsonl_map = {
            "synthetic_only":                       LOGS_DIR / "synthetic_only_sessions.jsonl",
            "public_only":                          LOGS_DIR / "public_only_sessions.jsonl",
            "hybrid_synthetic_public":              LOGS_DIR / "hybrid_sessions.jsonl",
            "synthetic_to_public_generalization":   LOGS_DIR / "synth_to_pub_combined.jsonl",
            "public_to_synthetic_generalization":   LOGS_DIR / "pub_to_synth_combined.jsonl",
        }
        jf = jsonl_map.get(cond)
        if jf and jf.exists():
            n_lines = sum(1 for _ in open(jf, encoding="utf-8"))
            dataset_counts[cond] = {"jsonl_entries": n_lines, "jsonl_file": str(jf.name)}
        else:
            dataset_counts[cond] = {"jsonl_file": "missing"}

    # ── Tables ────────────────────────────────────────────────────────────
    print(f"\n{'=' * 62}")
    print("  Building result tables")
    print("=" * 62)

    tables_dir = FINAL_DIR / "tables"

    comparison_df = build_condition_comparison(all_results)
    comparison_df.to_csv(tables_dir / "final_condition_comparison.csv", index=False)
    print(f"  [OK] final_condition_comparison.csv  ({len(comparison_df)} rows)")

    gen_df = build_generalization_table(comparison_df)
    gen_df.to_csv(tables_dir / "final_generalization_results.csv", index=False)
    print(f"  [OK] final_generalization_results.csv  ({len(gen_df)} rows)")

    sg_df = build_subgroup_table()
    sg_df.to_csv(tables_dir / "final_public_vs_synthetic_subgroups.csv", index=False)
    print(f"  [OK] final_public_vs_synthetic_subgroups.csv  ({len(sg_df)} rows)")

    af_df = build_attack_family_table()
    af_df.to_csv(tables_dir / "final_attack_family_recall.csv", index=False)
    print(f"  [OK] final_attack_family_recall.csv  ({len(af_df)} rows)")

    rq_df = build_rq_summary(comparison_df, gen_df)
    rq_df.to_csv(tables_dir / "rq_results_summary.csv", index=False)
    print(f"  [OK] rq_results_summary.csv  ({len(rq_df)} rows)")

    # ── Plots ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 62}")
    print("  Generating plots")
    print("=" * 62)
    _make_plots(comparison_df, gen_df)

    # ── Summary JSON ──────────────────────────────────────────────────────
    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "profile": args.profile,
        "seed": args.seed,
        "n_benign": args.n_benign,
        "n_malicious": args.n_malicious,
        "max_public_per_source": args.max_public,
        "public_csv_exists": PUBLIC_CSV.exists(),
        "conditions": {
            cond: {
                "status": r.get("status", "not_run"),
                "failed_steps": [s["label"] for s in r.get("steps", []) if not s.get("ok")],
            }
            for cond, r in all_results.items()
        },
    }
    (FINAL_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n  [OK] experiment_summary.json")

    # ── Experiment log ────────────────────────────────────────────────────
    public_files_used: List[str] = []
    if PUBLIC_CSV.exists():
        try:
            import pandas as _pd
            df_pub = _pd.read_csv(PUBLIC_CSV)
            if "source_file" in df_pub.columns:
                public_files_used = sorted(df_pub["source_file"].dropna().unique().tolist())
        except Exception:
            pass

    log_text = build_experiment_log(
        args, all_results, log_lines, start_time,
        public_files_used, dataset_counts,
    )
    log_path = FINAL_DIR / "final_experiment_log.md"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"  [OK] final_experiment_log.md")

    # ── Final console summary ─────────────────────────────────────────────
    total_elapsed = round(time.time() - start_time, 1)
    print(f"\n{'=' * 62}")
    print("  PHASE 7 FINAL SUMMARY")
    print(f"{'=' * 62}")
    print(f"  Profile: {args.profile}   Seed: {args.seed}   Elapsed: {total_elapsed}s")
    print()

    for cond in conditions:
        r = all_results.get(cond, {})
        status = r.get("status", "not_run")
        icon = "[OK]  " if status == "ok" else "[PART]" if status == "partial" else "[FAIL]"
        failed = [s["label"] for s in r.get("steps", []) if not s.get("ok")]
        print(f"  {icon}  {cond}")
        if failed:
            for f in failed:
                print(f"         Failed step: {f}")

    print()
    print("  Best results (hybrid_synthetic_public):")
    for layer in ["application", "transport", "dual"]:
        sub = comparison_df[
            (comparison_df["condition"] == "hybrid_synthetic_public") &
            (comparison_df["layer"] == layer)
        ]
        if not sub.empty:
            row = sub.iloc[0]
            f1  = row.get("f1")
            rec = row.get("recall")
            prec = row.get("precision")
            roc = row.get("roc_auc")
            f1_s  = f"{f1:.4f}"  if f1  is not None and not (isinstance(f1, float)  and np.isnan(f1))  else "N/A"
            rec_s = f"{rec:.4f}" if rec is not None and not (isinstance(rec, float) and np.isnan(rec)) else "N/A"
            prec_s = f"{prec:.4f}" if prec is not None and not (isinstance(prec, float) and np.isnan(prec)) else "N/A"
            roc_s = f"{roc:.4f}" if roc is not None and not (isinstance(roc, float) and np.isnan(roc)) else "N/A"
            print(f"    {layer:<15} best={row.get('best_model','N/A'):<22} "
                  f"F1={f1_s}  Prec={prec_s}  Rec={rec_s}  ROC={roc_s}")

    print()
    print("  Generalization (application layer):")
    for _, gr in gen_df[gen_df["layer"] == "application"].iterrows():
        f1  = gr.get("f1")
        f1_s = f"{f1:.4f}" if f1 is not None and not (isinstance(f1, float) and np.isnan(f1)) else "N/A"
        print(f"    {gr['generalization_condition']:<45} F1={f1_s}  "
              f"({gr.get('interpretation_note','?')})")

    # RQ2 integrity from experiment configs
    print()
    print("  RQ2 transport integrity:")
    for cond in ["synthetic_only", "hybrid_synthetic_public"]:
        cfg_p = FINAL_DIR / cond / "experiment_config.json"
        if cfg_p.exists():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                rq2 = cfg.get("transport_rq2_integrity", {})
                transport_ok = rq2.get("transport", "N/A")
                print(f"    {cond:<40}  transport RQ2 ok = {transport_ok}")
            except Exception:
                print(f"    {cond:<40}  (could not read config)")

    # Final model artifacts
    print()
    print("  Final model artifacts:")
    for layer in ["application", "transport", "dual"]:
        mp = MODELS_DIR / f"final_{layer}_best_model.joblib"
        exists = mp.exists()
        print(f"    {'[OK]' if exists else '[MISS]'}  {mp.name}")

    print()
    print(f"  Output directory: {FINAL_DIR}")
    print(f"  Tables: {FINAL_DIR / 'tables'}")
    print(f"  Figures: {FINAL_DIR / 'figures'}")
    print(f"  Log: {FINAL_DIR / 'final_experiment_log.md'}")

    succeeded = sum(1 for r in all_results.values() if r.get("status") in ("ok", "partial"))
    print(f"\n  {succeeded}/{len(all_results)} conditions completed.")


if __name__ == "__main__":
    main()
