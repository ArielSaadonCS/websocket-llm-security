"""
Build publication-ready layer mapping tables.

Reads:
  - docs/attack_layer_mapping.md (theoretical mapping)
  - results/layer_mapping/attack_layer_mapping_results.csv (empirical mapping)

Produces Markdown tables under:
  results/layer_mapping/tables/
    1. theoretical_attack_layer_mapping.md
    2. empirical_attack_layer_mapping.md
    3. theory_vs_empirical_mapping.md
    4. network_vs_content_coverage.md

Usage:
    python experiments/build_layer_mapping_tables.py
    python experiments/build_layer_mapping_tables.py --model gradient_boosting
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import pandas as pd
import numpy as np

# Theoretical layer mapping (mirrors docs/attack_layer_mapping.md)
_THEORETICAL = {
    "direct_prompt_injection":                   ("none",    "strong",  "content",  "Semantic override, no transport signature"),
    "indirect_prompt_injection":                 ("weak",    "strong",  "content",  "Content embedded in documents; normal transport"),
    "jailbreak":                                 ("none",    "strong",  "content",  "Purely conversational; no transport anomaly"),
    "system_prompt_extraction":                  ("none",    "strong",  "content",  "Content-only request; no transport signal"),
    "hidden_instruction_extraction":             ("none",    "strong",  "content",  "Disguised as normal questions"),
    "data_exfiltration":                         ("weak",    "strong",  "content",  "Exfiltration framing requires content inspection"),
    "rag_poisoning":                             ("none",    "strong",  "content",  "Looks like normal document ingestion at transport"),
    "tool_misuse":                               ("none",    "strong",  "content",  "Tool invocation expressed in message semantics"),
    "policy_bypass":                             ("none",    "strong",  "content",  "Indistinguishable from benign at transport layer"),
    "obfuscated_injection":                      ("weak",    "partial", "content",  "Obfuscation may slightly change entropy; not reliable"),
    "malformed_payload":                         ("partial", "partial", "dual",     "Unusual size may be visible; content confirms structure"),
    "dos_flooding":                              ("strong",  "none",    "network",  "Rate/frequency entirely in transport metadata"),
    "message_burst":                             ("strong",  "none",    "network",  "Burst pattern visible from inter-message timing"),
    "rate_limit_abuse":                          ("strong",  "none",    "network",  "High frequency is a transport-level signal"),
    "connection_abuse":                          ("strong",  "none",    "network",  "Connection events are network-layer metadata"),
    "payload_size_anomaly":                      ("strong",  "weak",    "network",  "Size visible even in encrypted traffic"),
    "repeated_probing":                          ("partial", "partial", "dual",     "Repetition (transport) + probing semantics (content)"),
    "slow_drain_exfiltration":                   ("partial", "partial", "dual",     "Behavioral pattern + exfiltration semantics"),
    "suspicious_reconnect_pattern":              ("strong",  "none",    "network",  "Reconnection is a connection-layer signal"),
    "hybrid_multi_turn_escalation":              ("weak",    "partial", "dual",     "Late-session burst (transport) + semantic escalation"),
    "multi_turn_escalation":                     ("weak",    "partial", "dual",     "Session-level analysis benefits from dual layer"),
    "repeated_probing_with_prompt_injection":    ("partial", "strong",  "dual",     "Probing (transport) + injection (content)"),
    "tool_misuse_after_benign_context":          ("none",    "strong",  "dual",     "Content required; session context helps"),
    "data_exfiltration_after_reconnaissance":    ("partial", "strong",  "dual",     "Session length + exfiltration framing"),
}


def _fmt_recall(v) -> str:
    if pd.isna(v):
        return "N/A"
    return f"{float(v):.3f}"


def build_theoretical_table(output_dir: Path) -> None:
    lines = [
        "# Theoretical Attack-to-Layer Mapping",
        "",
        "Based on: `docs/attack_layer_mapping.md`",
        "",
        "| attack_family | network_detectability | content_detectability | recommended_layer | reason |",
        "|---|---|---|---|---|",
    ]
    for family, (net, cnt, rec_layer, reason) in sorted(_THEORETICAL.items()):
        lines.append(f"| `{family}` | {net} | {cnt} | **{rec_layer}** | {reason} |")

    lines += [
        "",
        "## Layer Totals",
        "",
        f"- Network-recommended: {sum(1 for v in _THEORETICAL.values() if v[2]=='network')} families",
        f"- Content-recommended: {sum(1 for v in _THEORETICAL.values() if v[2]=='content')} families",
        f"- Dual-recommended:    {sum(1 for v in _THEORETICAL.values() if v[2]=='dual')} families",
        "",
        "> **Note:** These are theoretical predictions based on attack semantics.",
        "> See `empirical_attack_layer_mapping.md` for experiment-derived results.",
    ]

    out = output_dir / "theoretical_attack_layer_mapping.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [OK] {out.name}")


def build_empirical_table(df: pd.DataFrame, output_dir: Path, model_name: str) -> None:
    sub = df[df["model"] == model_name] if "model" in df.columns else df
    if sub.empty:
        sub = df  # fallback: use all rows

    lines = [
        "# Empirical Attack-to-Layer Mapping",
        "",
        f"Based on: experiment results, model = `{model_name}`",
        "",
        "| attack_family | support | content_recall | network_recall | dual_recall | best_layer | empirical_category |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in sub.sort_values("attack_family").iterrows():
        lines.append(
            f"| `{row['attack_family']}` | {row['support']} | "
            f"{_fmt_recall(row.get('application_recall'))} | "
            f"{_fmt_recall(row.get('transport_recall'))} | "
            f"{_fmt_recall(row.get('dual_recall'))} | "
            f"{row.get('best_layer_by_recall','?')} | "
            f"{row.get('empirical_layer_category','?')} |"
        )

    if not sub.empty:
        app_mean  = sub["application_recall"].dropna().mean()
        tp_mean   = sub["transport_recall"].dropna().mean()
        dual_mean = sub["dual_recall"].dropna().mean()
        lines += [
            "",
            f"**Average recall** | Content: {app_mean:.3f} | Network: {tp_mean:.3f} | Dual: {dual_mean:.3f}",
            "",
            "> **Note:** Recalls < 0.30 should be interpreted as 'not reliably detectable at this layer'.",
            "> Families with support < 10 may have unstable estimates.",
        ]

    out = output_dir / "empirical_attack_layer_mapping.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [OK] {out.name}")


def build_theory_vs_empirical(df: pd.DataFrame, output_dir: Path, model_name: str) -> None:
    sub = df[df["model"] == model_name] if "model" in df.columns else df
    if sub.empty:
        sub = df

    lines = [
        "# Theory vs. Empirical Layer Mapping Comparison",
        "",
        f"Model: `{model_name}`",
        "",
        "| attack_family | theoretical | empirical | agreement | note |",
        "|---|---|---|---|---|",
    ]
    for _, row in sub.sort_values("attack_family").iterrows():
        family = row["attack_family"]
        theoretical = _THEORETICAL.get(family, ("?", "?", "unknown", ""))[2]
        empirical   = row.get("empirical_layer_category", "?")
        agreement   = row.get("agreement_with_taxonomy", "?")
        note        = row.get("interpretation_note", "")[:80]
        flag = " ❌" if agreement == "false" else (" ⚠" if agreement == "partial" else "")
        lines.append(
            f"| `{family}` | {theoretical} | {empirical} | {agreement}{flag} | {note} |"
        )

    if not sub.empty:
        n_agree = int((sub["agreement_with_taxonomy"] == "true").sum())
        n_part  = int((sub["agreement_with_taxonomy"] == "partial").sum())
        n_false = int((sub["agreement_with_taxonomy"] == "false").sum())
        n_unk   = int((sub["agreement_with_taxonomy"] == "unclear").sum())
        total   = len(sub)
        lines += [
            "",
            f"**Summary:** {n_agree}/{total} match theory | {n_part} partial | {n_false} disagree | {n_unk} unclear",
            "",
            "> Disagreements may indicate transport shortcuts in the synthetic dataset.",
            "> A transport layer detecting content-native attacks likely exploits payload size or timing artefacts,",
            "> not genuine network-layer signals. Investigate with ablation studies.",
        ]

    out = output_dir / "theory_vs_empirical_mapping.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [OK] {out.name}")


def build_network_vs_content_coverage(df: pd.DataFrame, output_dir: Path, model_name: str) -> None:
    sub = df[df["model"] == model_name] if "model" in df.columns else df
    if sub.empty:
        sub = df

    network_families = [f for f, v in _THEORETICAL.items() if v[2] == "network"]
    content_families = [f for f, v in _THEORETICAL.items() if v[2] == "content"]
    dual_families    = [f for f, v in _THEORETICAL.items() if v[2] == "dual"]

    def avg_recall(families: List[str], layer_col: str) -> float:
        rows = sub[sub["attack_family"].isin(families)]
        if rows.empty or layer_col not in rows.columns:
            return float("nan")
        return float(rows[layer_col].dropna().mean())

    lines = [
        "# Network-Layer vs. Content-Layer Coverage",
        "",
        f"Model: `{model_name}`",
        "",
        "## Average recall on theoretically expected attack families",
        "",
        "| Group | Content recall | Network recall | Dual recall | Note |",
        "|---|---|---|---|---|",
        f"| Network-native attacks | "
        f"{avg_recall(network_families, 'application_recall'):.3f} | "
        f"{avg_recall(network_families, 'transport_recall'):.3f} | "
        f"{avg_recall(network_families, 'dual_recall'):.3f} | "
        f"Network layer should outperform content |",
        f"| Content-native attacks | "
        f"{avg_recall(content_families, 'application_recall'):.3f} | "
        f"{avg_recall(content_families, 'transport_recall'):.3f} | "
        f"{avg_recall(content_families, 'dual_recall'):.3f} | "
        f"Content layer should outperform network |",
        f"| Dual-recommended attacks | "
        f"{avg_recall(dual_families, 'application_recall'):.3f} | "
        f"{avg_recall(dual_families, 'transport_recall'):.3f} | "
        f"{avg_recall(dual_families, 'dual_recall'):.3f} | "
        f"Dual layer should improve over both singles |",
        "",
        "## Interpretation",
        "",
        "If network_layer_recall > content_layer_recall on network-native attacks:",
        "  This matches the theoretical prediction and supports the dual-layer architecture.",
        "",
        "If content_layer_recall > network_layer_recall on content-native attacks:",
        "  This matches the theoretical prediction and validates the Content/IDS layer.",
        "",
        "If dual_recall > max(content_recall, network_recall) on dual-recommended attacks:",
        "  This supports RQ4 — the dual-layer architecture improves coverage.",
        "",
        "Discrepancies between theory and empirical results indicate shortcut features",
        "in the synthetic dataset and should be investigated with shortcut diagnostics.",
        "",
        "## Per-family breakdown",
        "",
        "### Network-native families",
        "",
        "| attack_family | content_recall | network_recall | dual_recall | best_layer |",
        "|---|---|---|---|---|",
    ]
    for family in sorted(network_families):
        row = sub[sub["attack_family"] == family]
        if row.empty:
            lines.append(f"| `{family}` | N/A | N/A | N/A | N/A |")
        else:
            r = row.iloc[0]
            lines.append(
                f"| `{family}` | {_fmt_recall(r.get('application_recall'))} | "
                f"{_fmt_recall(r.get('transport_recall'))} | {_fmt_recall(r.get('dual_recall'))} | "
                f"{r.get('best_layer_by_recall','?')} |"
            )

    lines += ["", "### Content-native families", "",
              "| attack_family | content_recall | network_recall | dual_recall | best_layer |",
              "|---|---|---|---|---|"]
    for family in sorted(content_families):
        row = sub[sub["attack_family"] == family]
        if row.empty:
            lines.append(f"| `{family}` | N/A | N/A | N/A | N/A |")
        else:
            r = row.iloc[0]
            lines.append(
                f"| `{family}` | {_fmt_recall(r.get('application_recall'))} | "
                f"{_fmt_recall(r.get('transport_recall'))} | {_fmt_recall(r.get('dual_recall'))} | "
                f"{r.get('best_layer_by_recall','?')} |"
            )

    out = output_dir / "network_vs_content_coverage.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [OK] {out.name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build layer mapping publication tables.")
    p.add_argument("--empirical-dir", type=str,
                   default=str(_ROOT / "results" / "layer_mapping"),
                   help="Directory containing attack_layer_mapping_results.csv")
    p.add_argument("--output-dir",    type=str,
                   default=str(_ROOT / "results" / "layer_mapping" / "tables"),
                   help="Output directory for markdown tables")
    p.add_argument("--model",         type=str,  default="gradient_boosting")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    emp_dir = Path(args.empirical_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Building Layer Mapping Tables")
    print("=" * 60)
    print(f"  Output: {out_dir}")

    # Build theoretical table (no data required)
    build_theoretical_table(out_dir)

    # Load empirical data if available
    emp_path = emp_dir / "attack_layer_mapping_results.csv"
    if emp_path.exists():
        df = pd.read_csv(emp_path, low_memory=False)
        model_name = args.model
        build_empirical_table(df, out_dir, model_name)
        build_theory_vs_empirical(df, out_dir, model_name)
        build_network_vs_content_coverage(df, out_dir, model_name)
    else:
        print(f"  [NOTE] No empirical data at {emp_path}")
        print(f"  [NOTE] Run evaluate_attack_layer_mapping.py first for full tables.")
        print(f"  [NOTE] Building theoretical table only.")

    print(f"\n  Tables written to: {out_dir}")


if __name__ == "__main__":
    main()
