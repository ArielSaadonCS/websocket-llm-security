"""
Full hard-mode reproducible experiment pipeline.

Runs the complete Phase 4 evaluation pipeline:
  1. Generate hard-mode labelled sessions
  2. Validate dataset
  3. Build application, transport, and dual datasets
  4. Run baseline evaluation
  5. Run shortcut diagnostics
  6. Run ablation studies
  7. Run session-level evaluation
  8. Generate plots
  9. Summarize results

All outputs are written to --output-dir (default: results/hardmode).

Usage:
    python experiments/run_hardmode_experiment.py
    python experiments/run_hardmode_experiment.py --benign-sessions 500 --malicious-sessions 500
    python experiments/run_hardmode_experiment.py --output-dir results/hardmode --seed 42
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))


def _run(cmd: list, label: str, timeout: int = 600) -> bool:
    print(f"\n{'=' * 60}")
    print(f"  STEP: {label}")
    print(f"{'=' * 60}")
    start = time.time()
    result = subprocess.run(
        [sys.executable] + cmd,
        capture_output=False,
        timeout=timeout,
    )
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"\n  [FAILED] {label} (exit code {result.returncode}, {elapsed:.1f}s)")
        return False
    print(f"\n  [OK] {label} ({elapsed:.1f}s)")
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full hard-mode experiment pipeline."
    )
    p.add_argument("--benign-sessions",    type=int,   default=1000)
    p.add_argument("--malicious-sessions", type=int,   default=1000)
    p.add_argument("--seed",               type=int,   default=42)
    p.add_argument("--output-dir",         type=str,   default="results/hardmode")
    p.add_argument("--skip-plots",         action="store_true")
    p.add_argument("--skip-ablations",     action="store_true")
    p.add_argument("--skip-session-level", action="store_true")
    p.add_argument("--use-public-sources", action="store_true")
    p.add_argument("--test-size",          type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(_ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path    = output_dir / "generated_labeled_sessions_hardmode.jsonl"
    dataset_dir   = output_dir / "datasets"
    baselines_dir = output_dir / "baselines"
    diag_dir      = output_dir / "diagnostics"
    ablation_dir  = output_dir / "ablations"
    session_dir   = output_dir / "session_level"
    figures_dir   = output_dir / "figures"

    print("=" * 60)
    print("  Hard-Mode Experiment Pipeline")
    print("=" * 60)
    print(f"  Benign sessions    : {args.benign_sessions}")
    print(f"  Malicious sessions : {args.malicious_sessions}")
    print(f"  Seed               : {args.seed}")
    print(f"  Output directory   : {output_dir}")

    success_log = []
    failure_log = []

    def step(cmd: list, label: str, timeout: int = 600):
        ok = _run(cmd, label, timeout)
        (success_log if ok else failure_log).append(label)
        return ok

    # ── Step 1: Generate hard-mode sessions ─────────────────────────────────
    gen_cmd = [
        "experiments/generate_labeled_sessions.py",
        "--benign-sessions",    str(args.benign_sessions),
        "--malicious-sessions", str(args.malicious_sessions),
        "--seed",               str(args.seed),
        "--output",             str(jsonl_path),
        "--hard-mode",
        "--hard-negative-ratio", "0.40",
        "--hybrid-attack-ratio", "0.15",
        "--keyword-free-malicious-ratio", "0.20",
        "--short-malicious-ratio", "0.10",
        "--long-benign-ratio", "0.12",
        "--template-noise-ratio", "0.25",
        "--obfuscation-ratio", "0.15",
    ]
    if args.use_public_sources:
        gen_cmd.append("--use-public-sources")

    if not step(gen_cmd, "Generate hard-mode sessions", timeout=300):
        print("\n[ABORT] Session generation failed. Cannot continue.")
        sys.exit(1)

    # ── Step 2: Validate ─────────────────────────────────────────────────────
    # validate_dataset.py reads from data/logs/ directly; we note the path but
    # it will validate whatever JSONL it finds. Copy the generated file there first.
    import shutil
    default_jsonl = _ROOT / "data" / "logs" / "generated_labeled_sessions.jsonl"
    shutil.copy2(jsonl_path, default_jsonl)
    step(["experiments/validate_dataset.py"], "Validate dataset")

    # ── Step 3: Build datasets ───────────────────────────────────────────────
    # We need to temporarily override the LOG_DIR / dataset dir.
    # build_dataset.py reads from data/logs/ by default, so we copy the file there
    # or use an env override. Since we cannot modify build_dataset.py's defaults
    # without code changes, we use the direct approach: copy/symlink the JSONL.
    # Instead, we build inline by importing the functions directly.

    print(f"\n{'=' * 60}")
    print(f"  STEP: Build datasets (inline)")
    print(f"{'=' * 60}")
    _build_ok = False
    try:
        import json
        import pandas as pd
        sys.path.insert(0, str(_ROOT))

        from security.application_layer.text_feature_extractor import extract_features as _app_extract
        from security.transport_layer.metadata_extractor import extract_metadata as _tp_extract
        from security.dual_layer.combined_features import combine_features as _dual_extract

        _TP_FIELDS = [
            "payload_size_bytes", "direction", "message_index_in_session",
            "time_since_previous_message_ms", "session_message_count_so_far",
            "cumulative_bytes_sent", "cumulative_bytes_received",
        ]
        _RESEARCH_META_FIELDS = [
            "label", "attack_type", "attack_family", "attack_stage", "session_label",
            "is_hard_negative", "is_obfuscated", "is_multi_turn", "is_public_source",
            "is_synthetic", "source_dataset", "source_id", "split_group_id",
            "session_id", "message_id", "direction", "created_by",
            "is_hybrid_attack_session", "escalation_step_index", "total_escalation_steps",
        ]

        entries = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except Exception:
                        pass

        def _meta(e):
            return {k: e.get(k, "") for k in _RESEARCH_META_FIELDS}

        def _tp_meta(e):
            return {k: e.get(k, 0) for k in _TP_FIELDS}

        app_rows, tp_rows, dual_rows = [], [], []
        for e in entries:
            if e.get("message_type") == "system":
                continue
            app_row = _app_extract(e.get("raw_message", ""))
            app_row.update(_meta(e))
            app_rows.append(app_row)

            tp_meta_dict = _tp_meta(e)
            tp_row = _tp_extract(**tp_meta_dict)
            tp_row.update(_meta(e))
            tp_rows.append(tp_row)

            dual_row = _dual_extract(raw_message=e.get("raw_message", ""), **tp_meta_dict)
            dual_row.update(_meta(e))
            dual_rows.append(dual_row)

        dataset_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(app_rows).to_csv(dataset_dir / "application_layer_dataset.csv",  index=False)
        pd.DataFrame(tp_rows).to_csv( dataset_dir / "transport_layer_dataset.csv",    index=False)
        pd.DataFrame(dual_rows).to_csv(dataset_dir / "dual_layer_dataset.csv",        index=False)

        print(f"  [OK] Built 3 CSV datasets -> {dataset_dir}")
        print(f"       Application : {len(app_rows)} rows")
        print(f"       Transport   : {len(tp_rows)} rows")
        print(f"       Dual        : {len(dual_rows)} rows")
        success_log.append("Build datasets")
        _build_ok = True
    except Exception as exc:
        print(f"  [FAILED] Build datasets: {exc}")
        failure_log.append("Build datasets")

    if not _build_ok:
        print("\n[ABORT] Cannot proceed without datasets.")
        sys.exit(1)

    # ── Step 4: Run baselines ────────────────────────────────────────────────
    step([
        "experiments/run_baselines.py",
        "--dataset-dir", str(dataset_dir),
        "--output-dir",  str(baselines_dir),
        "--seed",        str(args.seed),
        "--test-size",   str(args.test_size),
    ], "Run baseline evaluation", timeout=600)

    # ── Step 5: Shortcut diagnostics ─────────────────────────────────────────
    step([
        "experiments/diagnose_feature_shortcuts.py",
        "--dataset-dir", str(dataset_dir),
        "--output-dir",  str(diag_dir),
        "--seed",        str(args.seed),
    ], "Shortcut diagnostics")

    # ── Step 6: Ablation studies ─────────────────────────────────────────────
    if not args.skip_ablations:
        step([
            "experiments/run_ablation_studies.py",
            "--dataset-dir", str(dataset_dir),
            "--output-dir",  str(ablation_dir),
            "--seed",        str(args.seed),
            "--test-size",   str(args.test_size),
        ], "Ablation studies", timeout=600)

    # ── Step 7: Session-level evaluation ─────────────────────────────────────
    if not args.skip_session_level:
        step([
            "experiments/session_level_evaluation.py",
            "--dataset-dir", str(dataset_dir),
            "--output-dir",  str(session_dir),
            "--seed",        str(args.seed),
            "--test-size",   str(args.test_size),
            "--all-layers",
        ], "Session-level evaluation")

    # ── Step 8: Plots ────────────────────────────────────────────────────────
    if not args.skip_plots:
        step([
            "experiments/plot_results.py",
            "--results-dir", str(baselines_dir),
            "--output-dir",  str(figures_dir),
        ], "Generate plots")

    # ── Step 9: Summarize ────────────────────────────────────────────────────
    step([
        "experiments/summarize_results.py",
        "--results-dir", str(baselines_dir),
    ], "Summarize results")

    # ── Final report ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Succeeded : {len(success_log)}/{len(success_log)+len(failure_log)} steps")
    if failure_log:
        print(f"  Failed    : {failure_log}")
    print(f"\n  Output directory: {output_dir}")
    print(f"  Datasets      : {dataset_dir}")
    print(f"  Baselines     : {baselines_dir}")
    print(f"  Diagnostics   : {diag_dir}")
    if not args.skip_ablations:
        print(f"  Ablations     : {ablation_dir}")
    if not args.skip_session_level:
        print(f"  Session-level : {session_dir}")
    if not args.skip_plots:
        print(f"  Figures       : {figures_dir}")


if __name__ == "__main__":
    main()
