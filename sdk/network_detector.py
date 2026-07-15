"""
Network/Traffic layer detector.

Detects attacks based on transport metadata only — no content access.
This simulates detection in encrypted WebSocket traffic (RQ2).

Current implementation: rule-based heuristics.
When trained model artifacts are available, the model-based path is used instead.

All thresholds are conservative to avoid false positives on legitimate traffic.
"""

from typing import Any, Dict, Optional, Tuple

from sdk.schemas import METADATA_DEFAULTS


# ── Detection thresholds (tunable) ───────────────────────────────────────────

class NetworkDetectionConfig:
    dos_message_count_threshold: int = 40           # messages in session before flagging
    dos_rate_threshold: float = 5.0                  # messages per second
    burst_score_threshold: float = 0.85              # burst_score near 1 = very fast
    burst_msg_count_min: int = 8                     # minimum burst message count
    reconnect_abuse_threshold: int = 10              # reconnect_count for connection_abuse
    suspicious_reconnect_threshold: int = 15         # reconnect_count for suspicious pattern
    payload_anomaly_zscore: float = 3.0              # payload z-score threshold
    payload_anomaly_absolute: int = 2000             # absolute payload size (bytes)
    rate_abuse_msgs_per_sec: float = 1.5             # high rate (not DoS level)
    rate_abuse_min_count: int = 15                   # minimum messages in session
    slow_drain_min_duration_s: float = 120.0         # minimum session duration (seconds)
    slow_drain_min_msgs: int = 10                    # minimum messages for slow drain


_CFG = NetworkDetectionConfig()


def _normalize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Fill missing fields with safe defaults."""
    m = dict(METADATA_DEFAULTS)
    m.update(metadata)
    # Derive payload_size_bytes from raw_message length if not provided
    if m["payload_size_bytes"] == 0 and "raw_message" in metadata:
        m["payload_size_bytes"] = len(str(metadata["raw_message"]).encode("utf-8"))
    return m


def detect(
    metadata: Dict[str, Any],
    config: Optional[NetworkDetectionConfig] = None,
) -> Tuple[float, str, str, Dict[str, Any]]:
    """
    Run network-layer heuristic detection.

    Args:
        metadata: Transport metadata dict.
        config: Optional custom thresholds.

    Returns:
        (score, attack_type, reason, signals)
        score: [0.0, 1.0] — probability-like network risk score
        attack_type: predicted family (or "benign")
        reason: human-readable explanation
        signals: dict of triggered signal names and values
    """
    cfg = config or _CFG
    m = _normalize_metadata(metadata)

    signals: Dict[str, Any] = {}
    scores: Dict[str, float] = {}

    msg_count     = int(m["session_message_count_so_far"])
    mps           = float(m["messages_per_second"])
    rolling_rate  = float(m["rolling_message_rate"])
    burst_score   = float(m["burst_score"])
    reconnects    = int(m["reconnect_count"])
    payload_bytes = int(m["payload_size_bytes"])
    payload_zscore= float(m["payload_size_zscore"])
    session_dur_s = float(m["session_duration_ms"]) / 1000.0

    # ── DoS flooding detection ────────────────────────────────────────────────
    if msg_count >= cfg.dos_message_count_threshold and mps >= cfg.dos_rate_threshold:
        signals["dos_message_count"] = msg_count
        signals["dos_rate_mps"]      = round(mps, 3)
        scores["dos_flooding"] = min(1.0, 0.5 + (mps - cfg.dos_rate_threshold) / cfg.dos_rate_threshold * 0.5)

    # ── Message burst detection ───────────────────────────────────────────────
    if burst_score >= cfg.burst_score_threshold and msg_count >= cfg.burst_msg_count_min:
        signals["burst_score"]      = round(burst_score, 4)
        signals["burst_msg_count"]  = msg_count
        scores["message_burst"] = float(burst_score)

    # ── Rate limit abuse ──────────────────────────────────────────────────────
    if (rolling_rate >= cfg.rate_abuse_msgs_per_sec
            and msg_count >= cfg.rate_abuse_min_count
            and mps < cfg.dos_rate_threshold):
        signals["rolling_rate"] = round(rolling_rate, 3)
        scores["rate_limit_abuse"] = min(0.85, 0.4 + (rolling_rate - cfg.rate_abuse_msgs_per_sec) / 3.0)

    # ── Connection abuse ──────────────────────────────────────────────────────
    if reconnects >= cfg.reconnect_abuse_threshold:
        signals["reconnect_count"] = reconnects
        scores["connection_abuse"] = min(1.0, 0.5 + (reconnects - cfg.reconnect_abuse_threshold) / 20.0)

    # ── Suspicious reconnect pattern ──────────────────────────────────────────
    if reconnects >= cfg.suspicious_reconnect_threshold:
        signals["suspicious_reconnects"] = reconnects
        scores["suspicious_reconnect_pattern"] = min(0.95, reconnects / 40.0)

    # ── Payload size anomaly ──────────────────────────────────────────────────
    if (payload_zscore >= cfg.payload_anomaly_zscore
            or payload_bytes >= cfg.payload_anomaly_absolute):
        signals["payload_zscore"]   = round(payload_zscore, 3)
        signals["payload_bytes"]    = payload_bytes
        scores["payload_size_anomaly"] = min(0.9, max(
            payload_zscore / (cfg.payload_anomaly_zscore * 2),
            payload_bytes / (cfg.payload_anomaly_absolute * 2),
        ))

    # ── Slow-drain exfiltration ───────────────────────────────────────────────
    if (session_dur_s >= cfg.slow_drain_min_duration_s
            and msg_count >= cfg.slow_drain_min_msgs
            and mps < 0.1):  # very low rate
        signals["session_duration_s"] = round(session_dur_s, 1)
        signals["slow_drain_msg_count"] = msg_count
        scores["slow_drain_exfiltration"] = min(0.75, 0.3 + msg_count / cfg.slow_drain_min_msgs * 0.3)

    # ── Determine final score and attack type ─────────────────────────────────
    if not scores:
        return 0.0, "benign", "No network anomalies detected.", signals

    top_attack = max(scores, key=scores.get)
    top_score  = scores[top_attack]

    if top_score < 0.35:
        return top_score, "benign", f"Network signals present but below threshold: {list(signals.keys())}", signals

    reasons = {
        "dos_flooding":             f"High-rate flooding detected: {msg_count} messages at {mps:.2f} msg/s",
        "message_burst":            f"Message burst detected: burst_score={burst_score:.3f} with {msg_count} messages",
        "rate_limit_abuse":         f"Elevated message rate: {rolling_rate:.2f} msg/s over {msg_count} messages",
        "connection_abuse":         f"Connection abuse: {reconnects} reconnect events in session",
        "suspicious_reconnect_pattern": f"Suspicious reconnect pattern: {reconnects} reconnects",
        "payload_size_anomaly":     f"Unusual payload size: {payload_bytes} bytes (z-score={payload_zscore:.2f})",
        "slow_drain_exfiltration":  f"Slow-drain pattern: {msg_count} messages over {session_dur_s:.0f}s",
    }
    reason = reasons.get(top_attack, f"Network anomaly detected: {top_attack}")

    return round(top_score, 4), top_attack, reason, signals
