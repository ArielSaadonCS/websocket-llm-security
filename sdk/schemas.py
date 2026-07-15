"""
SDK data schemas.

Defines input/output types for the WebSocket LLM Security Detector SDK.
All types are plain dicts for maximum portability — no external dependencies.
"""

from typing import Any, Dict, Optional


# ── Input schemas ─────────────────────────────────────────────────────────────

def make_message_input(
    raw_message: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Construct a well-formed message input dict.

    Args:
        raw_message: The WebSocket message payload text.
        metadata: Transport metadata dict (see METADATA_FIELDS for expected keys).

    Returns:
        Validated input dict.
    """
    return {
        "raw_message": raw_message,
        "metadata": metadata or {},
    }


METADATA_FIELDS = {
    # Core transport fields
    "payload_size_bytes":               int,
    "direction":                        str,   # "client_to_server" or "server_to_client"
    "message_index_in_session":         int,
    "time_since_previous_message_ms":   float,
    "session_message_count_so_far":     int,
    "cumulative_bytes_sent":            int,
    "cumulative_bytes_received":        int,
    # Network behavior fields
    "session_duration_ms":              float,
    "messages_per_second":              float,
    "rolling_message_rate":             float,
    "burst_score":                      float,
    "reconnect_count":                  int,
    "connection_sequence_id":           int,
    "time_since_previous_connection_ms": float,
    "max_payload_size_in_session":      int,
    "mean_payload_size_in_session":     float,
    "payload_size_zscore":              float,
    "direction_flip_rate":              float,
    "client_to_server_ratio":           float,
    "server_to_client_ratio":           float,
    "idle_gap_max_ms":                  float,
    "idle_gap_mean_ms":                 float,
}

METADATA_DEFAULTS: Dict[str, Any] = {
    "payload_size_bytes":               0,
    "direction":                        "client_to_server",
    "message_index_in_session":         0,
    "time_since_previous_message_ms":   0.0,
    "session_message_count_so_far":     0,
    "cumulative_bytes_sent":            0,
    "cumulative_bytes_received":        0,
    "session_duration_ms":              0.0,
    "messages_per_second":              0.0,
    "rolling_message_rate":             0.0,
    "burst_score":                      0.0,
    "reconnect_count":                  0,
    "connection_sequence_id":           0,
    "time_since_previous_connection_ms": 0.0,
    "max_payload_size_in_session":      0,
    "mean_payload_size_in_session":     0.0,
    "payload_size_zscore":              0.0,
    "direction_flip_rate":              0.0,
    "client_to_server_ratio":           0.5,
    "server_to_client_ratio":           0.5,
    "idle_gap_max_ms":                  0.0,
    "idle_gap_mean_ms":                 0.0,
}


# ── Output schema ─────────────────────────────────────────────────────────────

def make_detection_result(
    is_attack: bool,
    attack_type: str,
    detection_layer: str,
    confidence: float,
    reason: str,
    network_score: float,
    content_score: float,
    fusion_score: float,
    network_signals: Optional[Dict[str, Any]] = None,
    content_signals: Optional[Dict[str, Any]] = None,
    mode: str = "heuristic",
    model_version: Optional[str] = None,
    features_used_summary: Optional[Dict[str, Any]] = None,
    warnings: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Construct a standardised detection result dict.

    Fields:
        is_attack:              True if the message is classified as malicious.
        attack_type:            Predicted attack family (or "benign").
        detection_layer:        Which layer drove the decision: "network" / "content" / "dual" / "none".
        confidence:             [0.0, 1.0] combined confidence score.
        reason:                 Human-readable explanation.
        network_score:          [0.0, 1.0] score from the network/transport detector.
        content_score:          [0.0, 1.0] score from the content/IDS detector.
        fusion_score:           [0.0, 1.0] final fused score used for the decision.
        network_signals:        Dict of triggered network-level signals (optional).
        content_signals:        Dict of triggered content-level signals (optional).
        mode:                   "ml" if trained models were used, "heuristic" otherwise.
        model_version:          Identifier from model_metadata.json (or None).
        features_used_summary:  Summary of feature counts used per layer (or empty dict).
        warnings:               List of runtime warning strings (or empty list).
    """
    return {
        "is_attack":              bool(is_attack),
        "attack_type":            str(attack_type),
        "detection_layer":        str(detection_layer),
        "confidence":             round(float(confidence), 4),
        "reason":                 str(reason),
        "network_score":          round(float(network_score), 4),
        "content_score":          round(float(content_score), 4),
        "fusion_score":           round(float(fusion_score), 4),
        "network_signals":        network_signals or {},
        "content_signals":        content_signals or {},
        "mode":                   str(mode),
        "model_version":          model_version or "",
        "features_used_summary":  features_used_summary or {},
        "warnings":               list(warnings) if warnings else [],
    }
