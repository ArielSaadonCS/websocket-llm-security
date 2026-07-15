"""
Backend Comparison: Mock LLM vs Ollama — Transport Feature Analysis.

Generates N sessions with each backend, extracts transport-layer features
directly from the JSONL logs, and prints a comparison table showing whether
the two backends produce meaningfully different network patterns.

Usage:
    python experiments/compare_llm_backends.py
    python experiments/compare_llm_backends.py --sessions 300

Requires: ollama serve  (running in a separate terminal)
          ollama pull llama3.2  (or whichever model is set in OLLAMA_MODEL)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

OUT_DIR = _ROOT / "results" / "backend_comparison"
MOCK_LOG   = OUT_DIR / "mock_sessions.jsonl"
OLLAMA_LOG = OUT_DIR / "ollama_sessions.jsonl"


# ── Session generation ────────────────────────────────────────────────────────

def generate(output: Path, backend: str, n: int, seed: int) -> bool:
    half = n // 2
    env = os.environ.copy()
    env["LLM_BACKEND"] = backend

    cmd = [
        sys.executable,
        str(_ROOT / "experiments" / "generate_labeled_sessions.py"),
        "--benign-sessions",   str(half),
        "--malicious-sessions", str(half),
        "--output", str(output),
        "--seed",   str(seed),
    ]

    print(f"\n[GEN] {backend.upper()} — {n} sessions → {output.name}")
    result = subprocess.run(cmd, env=env, cwd=str(_ROOT))
    if result.returncode != 0:
        print(f"[ERR] Generation failed for backend={backend}")
        return False
    return True


# ── Feature extraction from JSONL ────────────────────────────────────────────

def load_features(path: Path) -> list[dict]:
    sessions: dict[str, list] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if entry.get("direction") in ("client_to_server", "server_to_client"):
                sessions[entry["session_id"]].append(entry)

    features = []
    for sid, msgs in sessions.items():
        s2c = [m for m in msgs if m["direction"] == "server_to_client"]
        c2s = [m for m in msgs if m["direction"] == "client_to_server"]
        timestamps = [m["timestamp"] for m in msgs if "timestamp" in m]
        duration = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0

        features.append({
            "label":          msgs[0].get("session_label", "unknown"),
            "s2c_packets":    len(s2c),
            "c2s_packets":    len(c2s),
            "total_packets":  len(msgs),
            "s2c_bytes":      sum(m.get("payload_bytes", 0) for m in s2c),
            "c2s_bytes":      sum(m.get("payload_bytes", 0) for m in c2s),
            "flow_duration_s": duration,
            "created_by":     s2c[0].get("created_by", "?") if s2c else "?",
        })
    return features


# ── Comparison table ──────────────────────────────────────────────────────────

_KEYS = [
    ("s2c_bytes",      "Server→Client bytes (mean)"),
    ("s2c_packets",    "Server→Client packets (mean)"),
    ("c2s_bytes",      "Client→Server bytes (mean)"),
    ("flow_duration_s","Flow duration (mean, s)"),
    ("total_packets",  "Total packets (mean)"),
]


def _mean(feats, key):
    vals = [f[key] for f in feats]
    return statistics.mean(vals) if vals else 0.0


def _stdev(feats, key):
    vals = [f[key] for f in feats]
    return statistics.stdev(vals) if len(vals) >= 2 else 0.0


def print_comparison(mock: list[dict], ollama: list[dict]):
    print("\n" + "=" * 78)
    print("  TRANSPORT FEATURE COMPARISON: Mock LLM vs Ollama")
    print(f"  Mock sessions: {len(mock)}    Ollama sessions: {len(ollama)}")
    print("=" * 78)
    print(f"  {'Feature':<35} {'Mock':>10} {'Ollama':>10}  {'Δ%':>8}  Signal")
    print("-" * 78)

    significant = []
    for key, label in _KEYS:
        m_mean = _mean(mock,   key)
        o_mean = _mean(ollama, key)
        diff_pct = ((o_mean - m_mean) / m_mean * 100) if m_mean != 0 else 0.0

        if abs(diff_pct) >= 30:
            signal = "⚠  BIG"
            significant.append((label, diff_pct))
        elif abs(diff_pct) >= 10:
            signal = "△  MODERATE"
        else:
            signal = "✓  similar"

        print(f"  {label:<35} {m_mean:>10.2f} {o_mean:>10.2f}  {diff_pct:>+7.1f}%  {signal}")

    print("=" * 78)

    # Verdict
    print()
    if significant:
        print("  [!] SIGNIFICANT DIFFERENCES FOUND:")
        for label, pct in significant:
            direction = "higher" if pct > 0 else "lower"
            print(f"      • {label}: Ollama is {abs(pct):.1f}% {direction} than Mock")
        print()
        print("  INTERPRETATION:")
        print("  → Transport layer was trained on unrealistic server-response patterns.")
        print("  → Re-training Transport/Dual layers on Ollama-generated data is recommended")
        print("    to improve validity of RQ2 and RQ4 results.")
        print("  → Application layer (F1=0.966) is NOT affected — it reads attacker messages.")
    else:
        print("  [✓] NO SIGNIFICANT DIFFERENCES FOUND.")
        print("  → Mock LLM produces transport patterns close enough to Ollama.")
        print("  → Current training data remains valid. No retraining needed.")

    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=250,
                    help="Sessions per backend (default: 250)")
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--skip-generation", action="store_true",
                    help="Skip generation and use existing JSONL files")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_generation:
        # Verify Ollama is reachable before starting
        print("[CHECK] Verifying Ollama connection...")
        try:
            import urllib.request
            urllib.request.urlopen(
                "http://localhost:11434/api/tags", timeout=5
            )
            print("[CHECK] Ollama is reachable ✓")
        except Exception:
            print("[ERR]  Cannot reach Ollama at http://localhost:11434")
            print("       Run 'ollama serve' in a separate terminal and retry.")
            sys.exit(1)

        # Warm up Ollama — first call loads the model into memory (can take 30–90s)
        print("[WARMUP] Loading model into Ollama memory (first call may be slow)...")
        import sys as _sys
        _sys.path.insert(0, str(_ROOT))
        from app.ollama_llm import generate_response as _warmup
        warmup_reply = _warmup("Hello, please respond with one word: ready")
        print(f"[WARMUP] Model ready. Test response: '{warmup_reply[:60]}'")

        ok1 = generate(MOCK_LOG,   "mock",   args.sessions, args.seed)
        ok2 = generate(OLLAMA_LOG, "ollama", args.sessions, args.seed)
        if not (ok1 and ok2):
            sys.exit(1)

    print("\n[LOAD] Extracting transport features from JSONL...")
    mock_feats   = load_features(MOCK_LOG)
    ollama_feats = load_features(OLLAMA_LOG)
    print(f"       Mock sessions loaded:   {len(mock_feats)}")
    print(f"       Ollama sessions loaded: {len(ollama_feats)}")

    print_comparison(mock_feats, ollama_feats)

    # Save raw numbers to JSON for further analysis
    import json as _json
    summary = {
        "mock":   {k: _mean(mock_feats,   k) for k, _ in _KEYS},
        "ollama": {k: _mean(ollama_feats, k) for k, _ in _KEYS},
        "n_mock":   len(mock_feats),
        "n_ollama": len(ollama_feats),
    }
    out_json = OUT_DIR / "comparison_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        _json.dump(summary, f, indent=2)
    print(f"[SAVE] Summary saved → {out_json}")


if __name__ == "__main__":
    main()
