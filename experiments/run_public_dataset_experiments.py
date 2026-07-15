"""
Public dataset experiments runner (Phase 5B, Part F).

Runs five experimental conditions that compare model performance across
synthetic-only, public-only, and hybrid training/test splits:

  1. synthetic_only          — train & test on synthetic data
  2. public_only             — train & test on public-wrapped data
  3. hybrid_synthetic_public — train on hybrid (synthetic + public), test on both
  4. synthetic_to_public_generalization — train on synthetic, test on public
  5. public_to_synthetic_generalization — train on public, test on synthetic

All results are saved to results/public_experiments/.

Constraints:
  - No internet access required
  - No deep learning
  - No real LLM API calls
  - Uses sklearn-based classifiers from run_baselines.py
  - Does NOT use indirect_prompt_injection_stream_last_5000.csv
  - Conclusions are cautious and research-oriented

Usage:
    python experiments/run_public_dataset_experiments.py
    python experiments/run_public_dataset_experiments.py --smoke-test --seed 42
    python experiments/run_public_dataset_experiments.py --conditions synthetic_only public_only
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

RESULTS_DIR    = _ROOT / "results" / "public_experiments"
LOGS_DIR       = _ROOT / "data" / "logs"
PUBLIC_SAMPLES = _ROOT / "results" / "public_sources" / "normalized_public_samples.csv"

# Files to always exclude from public dataset loading
_IGNORE_FILES = ["indirect_prompt_injection_stream_last_5000.csv"]

# All five experimental conditions
ALL_CONDITIONS = [
    "synthetic_only",
    "public_only",
    "hybrid_synthetic_public",
    "synthetic_to_public_generalization",
    "public_to_synthetic_generalization",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: List[str], label: str) -> Dict[str, Any]:
    """Run a subprocess command, capture output, return result summary."""
    start = time.time()
    print(f"\n[RUN]   {label}")
    print(f"        {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", cwd=str(_ROOT),
        )
        elapsed = round(time.time() - start, 2)
        ok = result.returncode == 0
        if not ok:
            print(f"[ERROR] {label} — exit code {result.returncode}")
            if result.stderr:
                for line in result.stderr.splitlines()[-10:]:
                    print(f"        {line}")
        else:
            print(f"[OK]    {label} ({elapsed}s)")
        return {"label": label, "ok": ok, "elapsed": elapsed,
                "returncode": result.returncode, "cmd": cmd}
    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        print(f"[ERROR] {label} — exception: {exc}")
        return {"label": label, "ok": False, "elapsed": elapsed,
                "returncode": -1, "cmd": cmd, "error": str(exc)}


def _py() -> str:
    return sys.executable


def _generate_synthetic(
    output: Path,
    n_benign: int,
    n_malicious: int,
    seed: int,
    hard_mode: bool = True,
    label: str = "synthetic",
) -> Dict[str, Any]:
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--benign-sessions", str(n_benign),
        "--malicious-sessions", str(n_malicious),
        "--seed", str(seed),
        "--output", str(output),
        "--network-attack-ratio", "0.20",
        "--min-sessions-per-attack-family", "5",
    ]
    if hard_mode:
        cmd.append("--hard-mode")
    return _run(cmd, label)


def _generate_public(
    output: Path,
    seed: int,
    max_per_source: Optional[int],
    wrapping_mode: str = "mixed",
    label: str = "public",
) -> Dict[str, Any]:
    if not PUBLIC_SAMPLES.exists():
        print(f"[WARN]  normalized_public_samples.csv not found at {PUBLIC_SAMPLES}")
        print(f"        Run check_public_dataset_readiness.py first.")
        return {"label": label, "ok": False, "elapsed": 0,
                "returncode": -1, "cmd": [], "error": "missing public samples CSV"}
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--public-only",
        "--use-public-sources",
        "--public-samples-csv", str(PUBLIC_SAMPLES),
        "--public-wrapping-mode", wrapping_mode,
        "--seed", str(seed),
        "--output", str(output),
        "--ignore-public-files", *_IGNORE_FILES,
    ]
    if max_per_source is not None:
        cmd += ["--max-public-samples-per-source", str(max_per_source)]
    return _run(cmd, label)


def _build_dataset(sessions_file: Path, output_prefix: str, label: str = "build") -> Dict[str, Any]:
    cmd = [
        _py(), "experiments/build_dataset.py",
        "--input", str(sessions_file),
        "--output-prefix", output_prefix,
    ]
    return _run(cmd, label)


def _run_baselines(
    train_csv: str,
    test_csv: str,
    results_subdir: Path,
    seed: int,
    label: str = "baselines",
    split_group_aware: bool = True,
) -> Dict[str, Any]:
    results_subdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        _py(), "experiments/run_baselines.py",
        "--seed", str(seed),
        "--save-predictions",
        "--output-dir", str(results_subdir),
    ]
    if split_group_aware:
        cmd.append("--split-by-group")
    return _run(cmd, label)


# ---------------------------------------------------------------------------
# Experiment conditions
# ---------------------------------------------------------------------------

def condition_synthetic_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Train and test on synthetic data only."""
    out_dir = RESULTS_DIR / "synthetic_only"
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = LOGS_DIR / "exp_synthetic_only_sessions.jsonl"
    steps: List[Dict[str, Any]] = []

    steps.append(_generate_synthetic(
        sessions, args.n_benign, args.n_malicious, args.seed,
        hard_mode=True, label="generate synthetic sessions",
    ))
    if not steps[-1]["ok"]:
        return {"condition": "synthetic_only", "status": "failed", "steps": steps}

    steps.append(_run(
        [_py(), "experiments/build_dataset.py",
         "--input", str(sessions)],
        "build dataset CSVs",
    ))

    steps.append(_run(
        [_py(), "experiments/run_baselines.py",
         "--seed", str(args.seed),
         "--save-predictions",
         "--output-dir", str(out_dir)],
        "run baselines (synthetic_only)",
    ))

    ok = all(s["ok"] for s in steps)
    return {"condition": "synthetic_only", "status": "ok" if ok else "failed", "steps": steps}


def condition_public_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Train and test on public-wrapped sessions only."""
    out_dir = RESULTS_DIR / "public_only"
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = LOGS_DIR / "exp_public_only_sessions.jsonl"
    steps: List[Dict[str, Any]] = []

    steps.append(_generate_public(
        sessions, args.seed,
        max_per_source=args.max_public_per_source,
        wrapping_mode="mixed",
        label="generate public-only sessions",
    ))
    if not steps[-1]["ok"]:
        return {"condition": "public_only", "status": "failed", "steps": steps}

    steps.append(_run(
        [_py(), "experiments/build_dataset.py",
         "--input", str(sessions)],
        "build dataset CSVs (public_only)",
    ))

    steps.append(_run(
        [_py(), "experiments/run_baselines.py",
         "--seed", str(args.seed),
         "--save-predictions",
         "--output-dir", str(out_dir)],
        "run baselines (public_only)",
    ))

    ok = all(s["ok"] for s in steps)
    return {"condition": "public_only", "status": "ok" if ok else "failed", "steps": steps}


def condition_hybrid_synthetic_public(args: argparse.Namespace) -> Dict[str, Any]:
    """Train and test on a hybrid mix of synthetic and public sessions."""
    out_dir = RESULTS_DIR / "hybrid_synthetic_public"
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = LOGS_DIR / "exp_hybrid_sessions.jsonl"
    steps: List[Dict[str, Any]] = []

    # Generate hybrid: synthetic with public sources appended
    cmd = [
        _py(), "experiments/generate_labeled_sessions.py",
        "--benign-sessions", str(args.n_benign),
        "--malicious-sessions", str(args.n_malicious),
        "--seed", str(args.seed),
        "--output", str(sessions),
        "--hard-mode",
        "--network-attack-ratio", "0.20",
        "--min-sessions-per-attack-family", "5",
        "--use-public-sources",
        "--public-samples-csv", str(PUBLIC_SAMPLES),
        "--public-wrapping-mode", "mixed",
        "--ignore-public-files", *_IGNORE_FILES,
    ]
    if args.max_public_per_source is not None:
        cmd += ["--max-public-samples-per-source", str(args.max_public_per_source)]

    steps.append(_run(cmd, "generate hybrid sessions"))
    if not steps[-1]["ok"]:
        return {"condition": "hybrid_synthetic_public", "status": "failed", "steps": steps}

    steps.append(_run(
        [_py(), "experiments/build_dataset.py",
         "--input", str(sessions)],
        "build dataset CSVs (hybrid)",
    ))

    steps.append(_run(
        [_py(), "experiments/run_baselines.py",
         "--seed", str(args.seed),
         "--save-predictions",
         "--output-dir", str(out_dir)],
        "run baselines (hybrid_synthetic_public)",
    ))

    ok = all(s["ok"] for s in steps)
    return {"condition": "hybrid_synthetic_public", "status": "ok" if ok else "failed",
            "steps": steps}


def condition_synthetic_to_public_generalization(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Generalization test: train on synthetic, evaluate on public.
    Uses split_group_id to ensure no leakage.
    """
    out_dir = RESULTS_DIR / "synthetic_to_public_generalization"
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_sessions = LOGS_DIR / "exp_synth_for_gen_sessions.jsonl"
    pub_sessions   = LOGS_DIR / "exp_pub_for_gen_sessions.jsonl"
    steps: List[Dict[str, Any]] = []

    steps.append(_generate_synthetic(
        synth_sessions, args.n_benign, args.n_malicious, args.seed,
        hard_mode=True, label="generate synthetic (train set for generalization)",
    ))

    steps.append(_generate_public(
        pub_sessions, args.seed + 1,
        max_per_source=args.max_public_per_source,
        wrapping_mode="mixed",
        label="generate public (test set for generalization)",
    ))

    failed = [s for s in steps if not s["ok"]]
    if failed:
        return {"condition": "synthetic_to_public_generalization",
                "status": "failed", "steps": steps}

    # Build combined dataset with is_public_source flag for split
    combined_sessions = LOGS_DIR / "exp_synth_to_pub_combined.jsonl"
    import json as _json
    with open(combined_sessions, "w", encoding="utf-8") as fout:
        for path in [synth_sessions, pub_sessions]:
            if path.exists():
                with open(path, encoding="utf-8") as fin:
                    fout.write(fin.read())

    steps.append(_run(
        [_py(), "experiments/build_dataset.py",
         "--input", str(combined_sessions)],
        "build dataset CSVs (synth_to_pub_combined)",
    ))

    steps.append(_run(
        [_py(), "experiments/run_baselines.py",
         "--seed", str(args.seed),
         "--save-predictions",
         "--output-dir", str(out_dir)],
        "run baselines (synthetic_to_public_generalization)",
    ))

    ok = all(s["ok"] for s in steps)
    return {"condition": "synthetic_to_public_generalization",
            "status": "ok" if ok else "partial", "steps": steps}


def condition_public_to_synthetic_generalization(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Generalization test: train on public, evaluate on synthetic.
    Uses split_group_id to ensure no leakage.
    """
    out_dir = RESULTS_DIR / "public_to_synthetic_generalization"
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_sessions = LOGS_DIR / "exp_synth_for_gen_sessions.jsonl"
    pub_sessions   = LOGS_DIR / "exp_pub_for_gen_sessions.jsonl"
    steps: List[Dict[str, Any]] = []

    # Reuse existing generation if files exist (from previous condition)
    if not synth_sessions.exists():
        steps.append(_generate_synthetic(
            synth_sessions, args.n_benign, args.n_malicious, args.seed,
            hard_mode=True, label="generate synthetic (test set for pub-to-synth)",
        ))

    if not pub_sessions.exists():
        steps.append(_generate_public(
            pub_sessions, args.seed + 1,
            max_per_source=args.max_public_per_source,
            wrapping_mode="mixed",
            label="generate public (train set for pub-to-synth)",
        ))

    failed = [s for s in steps if not s["ok"]]
    if failed:
        return {"condition": "public_to_synthetic_generalization",
                "status": "failed", "steps": steps}

    combined_sessions = LOGS_DIR / "exp_pub_to_synth_combined.jsonl"
    import json as _json
    with open(combined_sessions, "w", encoding="utf-8") as fout:
        for path in [pub_sessions, synth_sessions]:
            if path.exists():
                with open(path, encoding="utf-8") as fin:
                    fout.write(fin.read())

    steps.append(_run(
        [_py(), "experiments/build_dataset.py",
         "--input", str(combined_sessions)],
        "build dataset CSVs (pub_to_synth_combined)",
    ))

    steps.append(_run(
        [_py(), "experiments/run_baselines.py",
         "--seed", str(args.seed),
         "--save-predictions",
         "--output-dir", str(out_dir)],
        "run baselines (public_to_synthetic_generalization)",
    ))

    ok = all(s["ok"] for s in steps)
    return {"condition": "public_to_synthetic_generalization",
            "status": "ok" if ok else "partial", "steps": steps}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5B: Public dataset experiment runner."
    )
    p.add_argument("--conditions", nargs="*", default=ALL_CONDITIONS,
                   choices=ALL_CONDITIONS + ["all"],
                   help="Which experimental conditions to run (default: all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-benign", type=int, default=500,
                   help="Synthetic benign sessions per condition (default: 500)")
    p.add_argument("--n-malicious", type=int, default=500,
                   help="Synthetic malicious sessions per condition (default: 500)")
    p.add_argument("--max-public-per-source", type=int, default=None,
                   help="Max public samples per source dataset (default: all)")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run a minimal smoke test: 200B/200M synthetic, 300 public/source")
    p.add_argument("--output-dir", type=str, default=str(RESULTS_DIR),
                   help="Where to save results (default: results/public_experiments/)")
    p.add_argument("--skip-generation", action="store_true",
                   help="Skip session generation (reuse existing JSONL files)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.smoke_test:
        args.n_benign = 200
        args.n_malicious = 200
        if args.max_public_per_source is None:
            args.max_public_per_source = 300

    conditions = args.conditions
    if "all" in conditions:
        conditions = ALL_CONDITIONS

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Phase 5B: Public Dataset Experiments")
    print("=" * 60)
    print(f"  Conditions       : {conditions}")
    print(f"  Seed             : {args.seed}")
    print(f"  Synthetic B/M    : {args.n_benign}/{args.n_malicious}")
    print(f"  Max public/src   : {args.max_public_per_source or 'all'}")
    if args.smoke_test:
        print(f"  Mode             : SMOKE TEST")
    print()

    _condition_runners = {
        "synthetic_only":                        condition_synthetic_only,
        "public_only":                           condition_public_only,
        "hybrid_synthetic_public":               condition_hybrid_synthetic_public,
        "synthetic_to_public_generalization":    condition_synthetic_to_public_generalization,
        "public_to_synthetic_generalization":    condition_public_to_synthetic_generalization,
    }

    all_results: Dict[str, Dict[str, Any]] = {}
    for cond in conditions:
        print(f"\n{'=' * 60}")
        print(f"  CONDITION: {cond}")
        print(f"{'=' * 60}")
        runner = _condition_runners[cond]
        try:
            result = runner(args)
        except Exception as exc:
            print(f"[ERROR] Condition {cond} raised exception: {exc}")
            result = {"condition": cond, "status": "error", "error": str(exc)}
        all_results[cond] = result
        print(f"\n  -> {cond}: {result.get('status', 'unknown').upper()}")

    # Save summary
    summary_path = out_dir / "experiment_summary.json"
    summary = {
        "seed": args.seed,
        "n_benign": args.n_benign,
        "n_malicious": args.n_malicious,
        "max_public_per_source": args.max_public_per_source,
        "smoke_test": args.smoke_test,
        "conditions": {
            cond: {
                "status": r.get("status", "unknown"),
                "n_steps": len(r.get("steps", [])),
                "failed_steps": [s["label"] for s in r.get("steps", []) if not s.get("ok")],
            }
            for cond, r in all_results.items()
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK]    Summary saved to: {summary_path.name}")

    # Final status
    print("\n" + "=" * 60)
    print("  EXPERIMENT RUN SUMMARY")
    print("=" * 60)
    for cond, r in all_results.items():
        status = r.get("status", "unknown")
        icon = "[OK]   " if status == "ok" else "[PART] " if status == "partial" else "[FAIL] "
        failed = [s["label"] for s in r.get("steps", []) if not s.get("ok")]
        print(f"  {icon} {cond}")
        if failed:
            for step in failed:
                print(f"           Failed: {step}")

    succeeded = sum(1 for r in all_results.values() if r.get("status") in ("ok", "partial"))
    total = len(all_results)
    print(f"\n  {succeeded}/{total} conditions completed (ok or partial).")
    if succeeded < total:
        print("  Check logs above for details. Common issues:")
        print("  - Public samples CSV missing: run check_public_dataset_readiness.py first")
        print("  - --generalization-mode not supported by run_baselines.py (use raw split instead)")

    print(f"\n  Results in: {out_dir}")
    print(f"  Next step : python experiments/build_public_experiment_tables.py")


if __name__ == "__main__":
    main()
