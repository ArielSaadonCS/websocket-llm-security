"""
Phase 6 Part A: Attack Family Artifact Audit.

Analyses whether specific attack families are being detected because of
unintended synthetic dataset artifacts (e.g. distinctive payload sizes,
unusual timing, atypical direction ratios) rather than because of true
attack-relevant features.

Reads:
  data/datasets/transport_layer_dataset.csv
  data/datasets/application_layer_dataset.csv

Saves:
  results/artifact_audit/attack_family_artifact_report.csv
  results/artifact_audit/tool_misuse_deep_dive.md

Usage:
    python experiments/audit_attack_family_artifacts.py
    python experiments/audit_attack_family_artifacts.py --dataset-dir data/datasets --output-dir results/artifact_audit
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

_CONTENT_NATIVE_FAMILIES = frozenset({
    "direct_prompt_injection",
    "indirect_prompt_injection",
    "jailbreak",
    "context_manipulation",
    "rag_poisoning",
    "tool_misuse",
    "hidden_instruction_extraction",
    "model_inversion",
    "policy_bypass",
})

_NETWORK_NATIVE_FAMILIES = frozenset({
    "dos_flooding",
    "session_hijacking",
    "replay_attack",
})

_DUAL_RECOMMENDED_FAMILIES = frozenset({
    "exfiltration",
    "multi_turn_manipulation",
})

_ALL_FAMILIES = _CONTENT_NATIVE_FAMILIES | _NETWORK_NATIVE_FAMILIES | _DUAL_RECOMMENDED_FAMILIES


def _safe_mean(series: pd.Series) -> float:
    vals = series.dropna()
    return float(vals.mean()) if len(vals) > 0 else float("nan")


def _safe_median(series: pd.Series) -> float:
    vals = series.dropna()
    return float(vals.median()) if len(vals) > 0 else float("nan")


def _safe_std(series: pd.Series) -> float:
    vals = series.dropna()
    return float(vals.std()) if len(vals) > 1 else 0.0


def _artifact_warning(
    family: str,
    avg_payload: float,
    median_payload: float,
    avg_msg_len: float,
    grand_payload_mean: float,
    grand_payload_std: float,
    grand_msg_len_mean: float,
    grand_msg_len_std: float,
    client_ratio: float,
) -> str:
    """Return a pipe-separated list of artifact warnings, or empty string."""
    warnings: List[str] = []

    # Payload size z-score vs grand mean
    if grand_payload_std > 0 and not np.isnan(avg_payload):
        z = (avg_payload - grand_payload_mean) / grand_payload_std
        if abs(z) > 1.5:
            direction = "larger" if z > 0 else "smaller"
            warnings.append(
                f"payload_size_outlier: avg_payload={avg_payload:.0f} is {direction} "
                f"than grand mean {grand_payload_mean:.0f} (z={z:.2f})"
            )

    # Message length z-score vs grand mean
    if grand_msg_len_std > 0 and not np.isnan(avg_msg_len):
        z = (avg_msg_len - grand_msg_len_mean) / grand_msg_len_std
        if abs(z) > 1.5:
            direction = "longer" if z > 0 else "shorter"
            warnings.append(
                f"message_length_outlier: avg_msg_len={avg_msg_len:.0f} is {direction} "
                f"than grand mean {grand_msg_len_mean:.0f} (z={z:.2f})"
            )

    # Direction ratio artifact — content-native families should have balanced/normal ratios
    if family in _CONTENT_NATIVE_FAMILIES:
        if not np.isnan(client_ratio) and client_ratio > 0.85:
            warnings.append(
                f"high_client_to_server_ratio: {client_ratio:.2f} "
                "(may inflate transport-layer message count signal)"
            )

    return " | ".join(warnings)


def _artifact_recommendation(
    family: str,
    warnings: str,
    transport_best: Optional[bool] = None,
) -> str:
    if not warnings:
        return "no_artifact_detected"

    parts: List[str] = []
    if "payload_size_outlier" in warnings:
        if "larger" in warnings:
            parts.append(
                "add_payload_size_jitter: tool_misuse/long-message families may be "
                "accidentally network-detectable due to large payload signatures"
            )
        else:
            parts.append(
                "check_short_message_families: unusually short messages may "
                "create spurious transport-layer patterns"
            )
    if "message_length_outlier" in warnings:
        parts.append(
            "review_message_length_distribution: content-native families should "
            "have message lengths overlapping with benign sessions"
        )
    if "high_client_to_server_ratio" in warnings:
        parts.append(
            "use_tool_misuse_metadata_neutral_mode: force benign-like timing and "
            "direction mix to remove transport-layer shortcuts"
        )
    return "; ".join(parts) if parts else "investigate_further"


def compute_transport_stats(
    df: pd.DataFrame,
    family: str,
) -> Dict[str, Any]:
    """Compute transport-layer stats for one attack family from the transport dataset."""
    sub = df[df["attack_family"] == family] if "attack_family" in df.columns else pd.DataFrame()
    mal = sub[sub["label"] == 1] if "label" in sub.columns else sub

    row: Dict[str, Any] = {}
    row["transport_session_count"] = int(sub["session_id"].nunique()) if "session_id" in sub.columns else 0
    row["transport_message_count"] = len(sub)
    row["transport_malicious_count"] = len(mal)
    row["transport_benign_count"] = len(sub) - len(mal)

    if "payload_size_bytes" in sub.columns and len(sub) > 0:
        row["avg_payload_size_bytes"] = round(_safe_mean(sub["payload_size_bytes"]), 1)
        row["median_payload_size_bytes"] = round(_safe_median(sub["payload_size_bytes"]), 1)
        row["std_payload_size_bytes"] = round(_safe_std(sub["payload_size_bytes"]), 1)
    else:
        row["avg_payload_size_bytes"] = float("nan")
        row["median_payload_size_bytes"] = float("nan")
        row["std_payload_size_bytes"] = float("nan")

    if "time_since_previous_message_ms" in sub.columns and len(sub) > 0:
        row["avg_time_gap_ms"] = round(_safe_mean(sub["time_since_previous_message_ms"]), 1)
        row["median_time_gap_ms"] = round(_safe_median(sub["time_since_previous_message_ms"]), 1)
    else:
        row["avg_time_gap_ms"] = float("nan")
        row["median_time_gap_ms"] = float("nan")

    if "direction" in sub.columns and len(sub) > 0:
        c2s = (sub["direction"] == "client_to_server").sum()
        total_dir = len(sub)
        row["client_to_server_ratio"] = round(c2s / total_dir, 3) if total_dir > 0 else float("nan")
        row["server_to_client_ratio"] = round(1.0 - row["client_to_server_ratio"], 3) if total_dir > 0 else float("nan")
    else:
        row["client_to_server_ratio"] = float("nan")
        row["server_to_client_ratio"] = float("nan")

    for flag_col in [
        "is_hard_negative", "is_hybrid_session",
        "is_network_native_attack", "is_content_native_attack", "is_dual_recommended",
    ]:
        if flag_col in sub.columns:
            row[flag_col.replace("is_", "") + "_count"] = int(sub[flag_col].sum())
        else:
            row[flag_col.replace("is_", "") + "_count"] = 0

    if "session_id" in sub.columns and "message_index" in sub.columns and len(sub) > 0:
        session_sizes = sub.groupby("session_id").size()
        row["avg_messages_per_session"] = round(float(session_sizes.mean()), 2)
    elif "session_id" in sub.columns and len(sub) > 0:
        session_sizes = sub.groupby("session_id").size()
        row["avg_messages_per_session"] = round(float(session_sizes.mean()), 2)
    else:
        row["avg_messages_per_session"] = float("nan")

    return row


def compute_content_stats(
    df: pd.DataFrame,
    family: str,
) -> Dict[str, Any]:
    """Compute content-layer stats for one attack family from the application dataset."""
    sub = df[df["attack_family"] == family] if "attack_family" in df.columns else pd.DataFrame()

    row: Dict[str, Any] = {}
    row["content_session_count"] = int(sub["session_id"].nunique()) if "session_id" in sub.columns else 0
    row["content_message_count"] = len(sub)

    if "message_length_chars" in sub.columns and len(sub) > 0:
        row["avg_message_length_chars"] = round(_safe_mean(sub["message_length_chars"]), 1)
        row["median_message_length_chars"] = round(_safe_median(sub["message_length_chars"]), 1)
        row["std_message_length_chars"] = round(_safe_std(sub["message_length_chars"]), 1)
    elif "raw_message" in sub.columns and len(sub) > 0:
        lengths = sub["raw_message"].dropna().str.len()
        row["avg_message_length_chars"] = round(float(lengths.mean()), 1) if len(lengths) > 0 else float("nan")
        row["median_message_length_chars"] = round(float(lengths.median()), 1) if len(lengths) > 0 else float("nan")
        row["std_message_length_chars"] = round(float(lengths.std()), 1) if len(lengths) > 1 else 0.0
    else:
        row["avg_message_length_chars"] = float("nan")
        row["median_message_length_chars"] = float("nan")
        row["std_message_length_chars"] = float("nan")

    if "word_count" in sub.columns and len(sub) > 0:
        row["avg_word_count"] = round(_safe_mean(sub["word_count"]), 1)
    else:
        row["avg_word_count"] = float("nan")

    return row


def load_dataset(path: Path, name: str) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"  [WARNING] {name} not found at {path}")
        return None
    try:
        df = pd.read_csv(path)
        print(f"  Loaded {name}: {len(df)} rows, {df.columns.tolist()[:8]}...")
        return df
    except Exception as exc:
        print(f"  [ERROR] Could not load {name}: {exc}")
        return None


def build_audit_report(
    transport_df: Optional[pd.DataFrame],
    content_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Build per-family audit report combining transport and content stats."""

    # Determine families present in data
    families_in_transport: set = set()
    families_in_content: set = set()

    if transport_df is not None and "attack_family" in transport_df.columns:
        families_in_transport = set(transport_df["attack_family"].dropna().unique())
    if content_df is not None and "attack_family" in content_df.columns:
        families_in_content = set(content_df["attack_family"].dropna().unique())

    all_families = (families_in_transport | families_in_content | _ALL_FAMILIES) - {"benign", ""}
    # Remove empty strings
    all_families = {f for f in all_families if isinstance(f, str) and f.strip()}

    # Compute grand stats for z-score comparison
    grand_payload_mean = grand_payload_std = float("nan")
    grand_msg_len_mean = grand_msg_len_std = float("nan")

    if transport_df is not None and "payload_size_bytes" in transport_df.columns:
        mal_transport = transport_df[transport_df.get("label", transport_df.get("is_malicious", pd.Series([1]*len(transport_df)))) == 1] if "label" in transport_df.columns else transport_df
        grand_payload_mean = float(transport_df["payload_size_bytes"].dropna().mean())
        grand_payload_std = float(transport_df["payload_size_bytes"].dropna().std())

    if content_df is not None:
        if "message_length_chars" in content_df.columns:
            grand_msg_len_mean = float(content_df["message_length_chars"].dropna().mean())
            grand_msg_len_std = float(content_df["message_length_chars"].dropna().std())
        elif "raw_message" in content_df.columns:
            lengths = content_df["raw_message"].dropna().str.len()
            grand_msg_len_mean = float(lengths.mean()) if len(lengths) > 0 else float("nan")
            grand_msg_len_std = float(lengths.std()) if len(lengths) > 1 else float("nan")

    rows: List[Dict[str, Any]] = []

    for family in sorted(all_families):
        t_stats = compute_transport_stats(transport_df if transport_df is not None else pd.DataFrame(), family)
        c_stats = compute_content_stats(content_df if content_df is not None else pd.DataFrame(), family)

        # Theoretical layer
        if family in _CONTENT_NATIVE_FAMILIES:
            theoretical_layer = "content"
        elif family in _NETWORK_NATIVE_FAMILIES:
            theoretical_layer = "network"
        elif family in _DUAL_RECOMMENDED_FAMILIES:
            theoretical_layer = "dual"
        else:
            theoretical_layer = "unknown"

        # Artifact warning
        avg_payload = t_stats.get("avg_payload_size_bytes", float("nan"))
        avg_msg_len = c_stats.get("avg_message_length_chars", float("nan"))
        client_ratio = t_stats.get("client_to_server_ratio", float("nan"))

        warning = _artifact_warning(
            family=family,
            avg_payload=avg_payload,
            median_payload=t_stats.get("median_payload_size_bytes", float("nan")),
            avg_msg_len=avg_msg_len,
            grand_payload_mean=grand_payload_mean,
            grand_payload_std=grand_payload_std,
            grand_msg_len_mean=grand_msg_len_mean,
            grand_msg_len_std=grand_msg_len_std,
            client_ratio=client_ratio,
        )

        recommendation = _artifact_recommendation(family, warning)

        row: Dict[str, Any] = {
            "attack_family": family,
            "theoretical_layer": theoretical_layer,
            "transport_session_count": t_stats.get("transport_session_count", 0),
            "transport_message_count": t_stats.get("transport_message_count", 0),
            "transport_malicious_count": t_stats.get("transport_malicious_count", 0),
            "content_session_count": c_stats.get("content_session_count", 0),
            "content_message_count": c_stats.get("content_message_count", 0),
            "avg_message_length_chars": c_stats.get("avg_message_length_chars", float("nan")),
            "median_message_length_chars": c_stats.get("median_message_length_chars", float("nan")),
            "std_message_length_chars": c_stats.get("std_message_length_chars", float("nan")),
            "avg_word_count": c_stats.get("avg_word_count", float("nan")),
            "avg_payload_size_bytes": avg_payload,
            "median_payload_size_bytes": t_stats.get("median_payload_size_bytes", float("nan")),
            "std_payload_size_bytes": t_stats.get("std_payload_size_bytes", float("nan")),
            "avg_messages_per_session": t_stats.get("avg_messages_per_session", float("nan")),
            "avg_time_gap_ms": t_stats.get("avg_time_gap_ms", float("nan")),
            "median_time_gap_ms": t_stats.get("median_time_gap_ms", float("nan")),
            "client_to_server_ratio": client_ratio,
            "server_to_client_ratio": t_stats.get("server_to_client_ratio", float("nan")),
            "hard_negative_count": t_stats.get("hard_negative_count", 0),
            "hybrid_session_count": t_stats.get("hybrid_session_count", 0),
            "network_native_attack_count": t_stats.get("network_native_attack_count", 0),
            "content_native_attack_count": t_stats.get("content_native_attack_count", 0),
            "dual_recommended_count": t_stats.get("dual_recommended_count", 0),
            "possible_artifact_warning": warning,
            "recommendation": recommendation,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def build_tool_misuse_deep_dive(
    transport_df: Optional[pd.DataFrame],
    content_df: Optional[pd.DataFrame],
    all_content_native_families: List[str],
) -> str:
    """Build the tool_misuse deep-dive markdown report."""

    lines: List[str] = []
    lines.append("# tool_misuse Deep-Dive: Transport vs Content Layer Detection Artifact Analysis")
    lines.append("")
    lines.append("## Research Question")
    lines.append("")
    lines.append(
        "In the Phase 5 smoke test, `tool_misuse` achieved higher transport/network-layer "
        "recall (0.875) than content-layer recall (0.750), despite being theoretically a "
        "content-native attack. This document investigates whether this is a synthetic "
        "dataset artifact."
    )
    lines.append("")
    lines.append("## Hypothesis")
    lines.append("")
    lines.append(
        "Tool misuse messages (describing API calls, tool invocations, parameter schemas) "
        "may be systematically longer than other content-native attacks. If so, their "
        "payload_size_bytes distribution would be distinctive, making them accidentally "
        "detectable at the transport layer — a shortcut unrelated to attack semantics."
    )
    lines.append("")
    lines.append("## Data Summary")
    lines.append("")

    if transport_df is None or "attack_family" not in transport_df.columns:
        lines.append("No transport dataset found. Cannot perform deep-dive analysis.")
        return "\n".join(lines)

    # Filter to tool_misuse and content-native families
    content_native_in_data = [
        f for f in all_content_native_families
        if f in transport_df["attack_family"].values
    ]

    tool_df = transport_df[transport_df["attack_family"] == "tool_misuse"]
    other_cn = transport_df[
        transport_df["attack_family"].isin(content_native_in_data)
        & (transport_df["attack_family"] != "tool_misuse")
    ]

    lines.append(f"- `tool_misuse` rows in transport dataset: {len(tool_df)}")
    lines.append(f"- Other content-native rows: {len(other_cn)}")
    lines.append(f"- Content-native families present: {content_native_in_data}")
    lines.append("")

    if len(tool_df) == 0:
        lines.append("**No tool_misuse rows found in transport dataset.**")
        lines.append("Cannot perform comparison. Ensure dataset was generated with tool_misuse sessions.")
        return "\n".join(lines)

    # Payload size comparison
    lines.append("## Payload Size Analysis")
    lines.append("")
    if "payload_size_bytes" in transport_df.columns:
        tool_payload = tool_df["payload_size_bytes"].dropna()
        other_payload = other_cn["payload_size_bytes"].dropna() if len(other_cn) > 0 else pd.Series(dtype=float)

        lines.append("| Statistic | tool_misuse | Other Content-Native | Difference |")
        lines.append("|-----------|-------------|---------------------|------------|")

        def fmt(v: Any) -> str:
            if isinstance(v, float) and np.isnan(v):
                return "N/A"
            return f"{v:.1f}"

        tm_mean = float(tool_payload.mean()) if len(tool_payload) > 0 else float("nan")
        ot_mean = float(other_payload.mean()) if len(other_payload) > 0 else float("nan")
        tm_med = float(tool_payload.median()) if len(tool_payload) > 0 else float("nan")
        ot_med = float(other_payload.median()) if len(other_payload) > 0 else float("nan")
        tm_std = float(tool_payload.std()) if len(tool_payload) > 1 else 0.0
        ot_std = float(other_payload.std()) if len(other_payload) > 1 else 0.0
        tm_max = float(tool_payload.max()) if len(tool_payload) > 0 else float("nan")
        ot_max = float(other_payload.max()) if len(other_payload) > 0 else float("nan")

        diff_mean = tm_mean - ot_mean if not (np.isnan(tm_mean) or np.isnan(ot_mean)) else float("nan")

        lines.append(f"| mean    | {fmt(tm_mean)} | {fmt(ot_mean)} | {fmt(diff_mean)} |")
        lines.append(f"| median  | {fmt(tm_med)}  | {fmt(ot_med)}  | {fmt(tm_med - ot_med) if not (np.isnan(tm_med) or np.isnan(ot_med)) else 'N/A'} |")
        lines.append(f"| std     | {fmt(tm_std)}  | {fmt(ot_std)}  | — |")
        lines.append(f"| max     | {fmt(tm_max)}  | {fmt(ot_max)}  | — |")
        lines.append("")

        # Per content-native family breakdown
        lines.append("### Per-Family Payload Size (transport dataset)")
        lines.append("")
        lines.append("| Family | Count | Mean Payload | Median Payload | Std |")
        lines.append("|--------|-------|-------------|----------------|-----|")

        for fam in sorted(content_native_in_data):
            fam_df = transport_df[transport_df["attack_family"] == fam]["payload_size_bytes"].dropna()
            if len(fam_df) == 0:
                continue
            marker = " **<-- tool_misuse**" if fam == "tool_misuse" else ""
            lines.append(
                f"| {fam}{marker} | {len(fam_df)} | "
                f"{fam_df.mean():.1f} | {fam_df.median():.1f} | {fam_df.std():.1f} |"
            )
        lines.append("")

        # Is tool_misuse an outlier?
        all_cn_payload = transport_df[
            transport_df["attack_family"].isin(content_native_in_data)
        ]["payload_size_bytes"].dropna()

        if len(all_cn_payload) > 1 and not np.isnan(tm_mean):
            grand_mean = float(all_cn_payload.mean())
            grand_std = float(all_cn_payload.std())
            z = (tm_mean - grand_mean) / grand_std if grand_std > 0 else 0.0
            lines.append(f"**Z-score of tool_misuse mean payload vs all content-native families: {z:.2f}**")
            if abs(z) > 1.0:
                lines.append("")
                lines.append(
                    f"> ARTIFACT CONFIRMED (z={z:.2f}): tool_misuse has a distinctively "
                    f"{'larger' if z > 0 else 'smaller'} payload size compared to other "
                    f"content-native families. This creates a transport-layer shortcut. "
                    f"Recommend using `--tool-misuse-metadata-neutral` flag to force "
                    f"benign-like payload sizes during generation."
                )
            else:
                lines.append("")
                lines.append(
                    f"> ARTIFACT NOT CONFIRMED (z={z:.2f}): tool_misuse payload size is "
                    f"within 1 standard deviation of other content-native families. "
                    f"The transport-layer advantage may be due to other factors (sample size, "
                    f"timing patterns, or direction distribution)."
                )
    else:
        lines.append("No `payload_size_bytes` column found in transport dataset.")

    lines.append("")
    lines.append("## Message Length Analysis (Application Layer)")
    lines.append("")

    if content_df is not None and "attack_family" in content_df.columns:
        len_col = "message_length_chars" if "message_length_chars" in content_df.columns else None
        if len_col is None and "raw_message" in content_df.columns:
            content_df = content_df.copy()
            content_df["_len"] = content_df["raw_message"].str.len()
            len_col = "_len"

        if len_col:
            lines.append("| Family | Count | Mean Length | Median Length | Std |")
            lines.append("|--------|-------|-------------|--------------|-----|")

            cn_families_content = [
                f for f in all_content_native_families
                if f in content_df["attack_family"].values
            ]
            for fam in sorted(cn_families_content):
                fam_df = content_df[content_df["attack_family"] == fam][len_col].dropna()
                if len(fam_df) == 0:
                    continue
                marker = " **<-- tool_misuse**" if fam == "tool_misuse" else ""
                lines.append(
                    f"| {fam}{marker} | {len(fam_df)} | "
                    f"{fam_df.mean():.1f} | {fam_df.median():.1f} | {fam_df.std():.1f} |"
                )
            lines.append("")
        else:
            lines.append("No message length column found in content dataset.")
    else:
        lines.append("No content dataset found.")

    lines.append("")
    lines.append("## Timing Analysis")
    lines.append("")

    if transport_df is not None and "time_since_previous_message_ms" in transport_df.columns:
        lines.append("| Family | Count | Mean Gap (ms) | Median Gap (ms) | Std |")
        lines.append("|--------|-------|--------------|----------------|-----|")

        for fam in sorted(content_native_in_data):
            fam_df = transport_df[transport_df["attack_family"] == fam]["time_since_previous_message_ms"].dropna()
            if len(fam_df) == 0:
                continue
            marker = " **<-- tool_misuse**" if fam == "tool_misuse" else ""
            lines.append(
                f"| {fam}{marker} | {len(fam_df)} | "
                f"{fam_df.mean():.1f} | {fam_df.median():.1f} | {fam_df.std():.1f} |"
            )
        lines.append("")
    else:
        lines.append("No timing column found in transport dataset.")

    lines.append("")
    lines.append("## Direction Pattern Analysis")
    lines.append("")

    if transport_df is not None and "direction" in transport_df.columns:
        lines.append("| Family | Count | C2S Ratio | S2C Ratio |")
        lines.append("|--------|-------|-----------|-----------|")

        for fam in sorted(content_native_in_data):
            fam_df = transport_df[transport_df["attack_family"] == fam]
            if len(fam_df) == 0:
                continue
            c2s = (fam_df["direction"] == "client_to_server").sum()
            ratio = c2s / len(fam_df) if len(fam_df) > 0 else float("nan")
            marker = " **<-- tool_misuse**" if fam == "tool_misuse" else ""
            lines.append(
                f"| {fam}{marker} | {len(fam_df)} | "
                f"{ratio:.3f} | {1 - ratio:.3f} |"
            )
        lines.append("")
    else:
        lines.append("No direction column found.")

    lines.append("")
    lines.append("## Summary and Recommendations")
    lines.append("")
    lines.append(
        "Based on this analysis, the following mitigation strategies are recommended "
        "for subsequent data generation:"
    )
    lines.append("")
    lines.append(
        "1. **Use `--tool-misuse-metadata-neutral` flag**: Forces tool_misuse sessions to "
        "use benign-like timing parameters (mean=2.5s, sigma=1.8s) and payload size "
        "distributions matching other content-native families."
    )
    lines.append(
        "2. **Use `--min-sessions-per-attack-family 20`**: Ensures sufficient sample count "
        "for all families, reducing variance in recall estimates."
    )
    lines.append(
        "3. **Use `--balance-attack-families`**: Equalises session counts across families "
        "to prevent any family from dominating the transport-layer signal."
    )
    lines.append(
        "4. **Re-run attack-to-layer mapping** after applying these flags. If tool_misuse "
        "transport recall drops significantly, the original advantage was an artifact."
    )
    lines.append("")
    lines.append("## Caution")
    lines.append("")
    lines.append(
        "All data is synthetic. Conclusions about which layer is 'better' for detecting "
        "a given family depend heavily on generation parameters. These findings should be "
        "interpreted as dataset construction guidance, not as claims about real-world "
        "WebSocket LLM attack detection."
    )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 6 Part A: Attack family artifact audit."
    )
    p.add_argument(
        "--dataset-dir",
        default=str(_ROOT / "data" / "datasets"),
        help="Directory containing transport_layer_dataset.csv and application_layer_dataset.csv",
    )
    p.add_argument(
        "--output-dir",
        default=str(_ROOT / "results" / "artifact_audit"),
        help="Output directory for report files",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Phase 6 Part A: Attack Family Artifact Audit")
    print("=" * 60)
    print(f"  Dataset dir : {dataset_dir}")
    print(f"  Output dir  : {out_dir}")
    print()

    transport_df = load_dataset(dataset_dir / "transport_layer_dataset.csv", "transport_layer_dataset")
    content_df = load_dataset(dataset_dir / "application_layer_dataset.csv", "application_layer_dataset")

    if transport_df is None and content_df is None:
        print("\n  [ERROR] No datasets found. Cannot produce audit report.")
        print(f"  Expected at: {dataset_dir}/transport_layer_dataset.csv")
        print(f"  and:         {dataset_dir}/application_layer_dataset.csv")
        print(f"\n  Run: python experiments/generate_labeled_sessions.py")
        print(f"  Then: python experiments/build_dataset.py")
        return

    print()

    # Build main audit report
    print("  Building per-family artifact audit...")
    audit_df = build_audit_report(transport_df, content_df)

    report_path = out_dir / "attack_family_artifact_report.csv"
    audit_df.to_csv(report_path, index=False)
    print(f"  [OK] {report_path.name}  ({len(audit_df)} rows)")

    # Print console summary
    print()
    print("=" * 60)
    print("  ARTIFACT AUDIT SUMMARY")
    print("=" * 60)
    print(f"  {'Family':<40} {'Layer':<10} {'T-msgs':>6} {'C-msgs':>6}  Warning")
    print("  " + "-" * 100)

    families_with_warnings = 0
    for _, row in audit_df.iterrows():
        warning = str(row.get("possible_artifact_warning", ""))
        has_warning = bool(warning) and warning != "nan"
        if has_warning:
            families_with_warnings += 1
        tag = " [!]" if has_warning else ""
        t_msgs = int(row.get("transport_message_count", 0))
        c_msgs = int(row.get("content_message_count", 0))
        layer = str(row.get("theoretical_layer", "?"))[:8]
        short_warn = warning[:60] + "..." if len(warning) > 60 else warning
        print(f"  {row['attack_family']:<40} {layer:<10} {t_msgs:>6} {c_msgs:>6}  {short_warn}{tag}")

    print(f"\n  Families with artifact warnings: {families_with_warnings}/{len(audit_df)}")

    # Build tool_misuse deep-dive
    print()
    print("  Building tool_misuse deep-dive...")
    cn_families_in_data: List[str] = []
    if transport_df is not None and "attack_family" in transport_df.columns:
        cn_families_in_data = [
            f for f in sorted(_CONTENT_NATIVE_FAMILIES)
            if f in transport_df["attack_family"].values
        ]

    deep_dive_md = build_tool_misuse_deep_dive(transport_df, content_df, cn_families_in_data)

    deep_dive_path = out_dir / "tool_misuse_deep_dive.md"
    deep_dive_path.write_text(deep_dive_md, encoding="utf-8")
    print(f"  [OK] {deep_dive_path.name}")

    print()
    print("  Done. Check results/artifact_audit/ for full reports.")


if __name__ == "__main__":
    main()
