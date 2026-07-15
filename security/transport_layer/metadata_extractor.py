"""
Transport-layer metadata extractor.

CRITICAL DESIGN CONSTRAINT:
    This module must NEVER receive or inspect raw_message, text content,
    or any payload-derived semantic field. It simulates detection in
    encrypted WebSocket traffic where payload bytes are opaque.

    This separation enforces the RQ2 experimental condition:
    "Can attacks be detected using only TCP/IP and WebSocket metadata?"

All parameters are quantitative metadata available from the transport layer.
"""

from typing import Dict, Any


def extract_metadata(
    payload_size_bytes: int,
    direction: str,
    message_index_in_session: int,
    time_since_previous_message_ms: float,
    session_message_count_so_far: int,
    cumulative_bytes_sent: int,
    cumulative_bytes_received: int,
    # Network/session-level features (optional — default to 0/neutral for backward compat)
    session_duration_ms: float = 0.0,
    messages_per_second: float = 0.0,
    rolling_message_rate: float = 0.0,
    burst_score: float = 0.0,
    reconnect_count: int = 0,
    connection_sequence_id: int = 0,
    time_since_previous_connection_ms: float = 0.0,
    max_payload_size_in_session: int = 0,
    mean_payload_size_in_session: float = 0.0,
    payload_size_zscore: float = 0.0,
    direction_flip_rate: float = 0.0,
    client_to_server_ratio: float = 0.5,
    server_to_client_ratio: float = 0.5,
    idle_gap_max_ms: float = 0.0,
    idle_gap_mean_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Derive transport-layer ML features from message metadata.
    No text content is accepted — parameter list enforces the RQ2 constraint.

    Core features (always available):
      payload_size_bytes, direction, message_index_in_session,
      time_since_previous_message_ms, session_message_count_so_far,
      cumulative_bytes_sent, cumulative_bytes_received

    Network behavior features (available when session-level stats are tracked):
      session_duration_ms, messages_per_second, rolling_message_rate,
      burst_score, reconnect_count, connection_sequence_id,
      time_since_previous_connection_ms, max_payload_size_in_session,
      mean_payload_size_in_session, payload_size_zscore,
      direction_flip_rate, client_to_server_ratio, server_to_client_ratio,
      idle_gap_max_ms, idle_gap_mean_ms

    Returns a flat dict of numerical features suitable for ML feature vectors.
    """
    total_bytes = cumulative_bytes_sent + cumulative_bytes_received

    # Fraction of session bytes that flowed client->server
    byte_direction_ratio = (
        cumulative_bytes_sent / total_bytes if total_bytes > 0 else 0.5
    )

    # Binary direction flag for classifiers that expect numeric input
    is_client_to_server = int(direction == "client_to_server")

    # Derive burst_score from timing if not explicitly provided
    # burst_score approaches 1 as inter-message gap approaches 0
    if burst_score == 0.0 and time_since_previous_message_ms > 0:
        burst_score = float(1.0 / (1.0 + time_since_previous_message_ms / 1000.0))

    # Derive messages_per_second from duration if not provided
    if messages_per_second == 0.0 and session_duration_ms > 0:
        messages_per_second = float(session_message_count_so_far / (session_duration_ms / 1000.0))

    # Derive max/mean payload defaults from current message if not provided
    if max_payload_size_in_session == 0:
        max_payload_size_in_session = int(payload_size_bytes)
    if mean_payload_size_in_session == 0.0:
        mean_payload_size_in_session = float(payload_size_bytes)

    # Derive direction ratios from cumulative counters if not provided
    total_messages = max(1, session_message_count_so_far + 1)
    if client_to_server_ratio == 0.5 and server_to_client_ratio == 0.5:
        # Use cumulative bytes as proxy for direction ratio when not directly tracked
        client_to_server_ratio = byte_direction_ratio
        server_to_client_ratio = 1.0 - byte_direction_ratio

    return {
        # Core transport features
        "payload_size_bytes":               int(payload_size_bytes),
        "is_client_to_server":              is_client_to_server,
        "message_index_in_session":         int(message_index_in_session),
        "time_since_previous_message_ms":   round(float(time_since_previous_message_ms), 3),
        "time_since_prev_sec":              round(float(time_since_previous_message_ms) / 1000.0, 4),
        "session_message_count_so_far":     int(session_message_count_so_far),
        "cumulative_bytes_sent":            int(cumulative_bytes_sent),
        "cumulative_bytes_received":        int(cumulative_bytes_received),
        "total_bytes_in_session":           int(total_bytes),
        "byte_direction_ratio":             round(byte_direction_ratio, 4),
        # Network behavior features
        "session_duration_ms":              round(float(session_duration_ms), 3),
        "messages_per_second":              round(float(messages_per_second), 6),
        "rolling_message_rate":             round(float(rolling_message_rate), 6),
        "burst_score":                      round(float(burst_score), 6),
        "reconnect_count":                  int(reconnect_count),
        "connection_sequence_id":           int(connection_sequence_id),
        "time_since_previous_connection_ms": round(float(time_since_previous_connection_ms), 3),
        "max_payload_size_in_session":      int(max_payload_size_in_session),
        "mean_payload_size_in_session":     round(float(mean_payload_size_in_session), 3),
        "payload_size_zscore":              round(float(payload_size_zscore), 6),
        "direction_flip_rate":              round(float(direction_flip_rate), 6),
        "client_to_server_ratio":           round(float(client_to_server_ratio), 4),
        "server_to_client_ratio":           round(float(server_to_client_ratio), 4),
        "idle_gap_max_ms":                  round(float(idle_gap_max_ms), 3),
        "idle_gap_mean_ms":                 round(float(idle_gap_mean_ms), 3),
    }
