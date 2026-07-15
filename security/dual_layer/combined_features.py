"""
Dual-layer feature combiner.

Merges application-layer text features with transport-layer metadata
into a single flat feature vector for RQ4 experiments.

Feature names are prefixed ("app_" / "tp_") to prevent collisions
and to make the source layer of each feature explicit in downstream analysis.
"""

from typing import Any, Dict

from security.application_layer.text_feature_extractor import extract_features as _app_extract
from security.transport_layer.metadata_extractor import extract_metadata as _tp_extract


def combine_features(
    raw_message: str,
    payload_size_bytes: int,
    direction: str,
    message_index_in_session: int,
    time_since_previous_message_ms: float,
    session_message_count_so_far: int,
    cumulative_bytes_sent: int,
    cumulative_bytes_received: int,
    # Network behavior features passed through to transport extractor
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
    Produce a combined feature dict from both detection layers.

    Application features are prefixed with "app_".
    Transport features are prefixed with "tp_".
    """
    app_features = _app_extract(raw_message)
    tp_features = _tp_extract(
        payload_size_bytes=payload_size_bytes,
        direction=direction,
        message_index_in_session=message_index_in_session,
        time_since_previous_message_ms=time_since_previous_message_ms,
        session_message_count_so_far=session_message_count_so_far,
        cumulative_bytes_sent=cumulative_bytes_sent,
        cumulative_bytes_received=cumulative_bytes_received,
        session_duration_ms=session_duration_ms,
        messages_per_second=messages_per_second,
        rolling_message_rate=rolling_message_rate,
        burst_score=burst_score,
        reconnect_count=reconnect_count,
        connection_sequence_id=connection_sequence_id,
        time_since_previous_connection_ms=time_since_previous_connection_ms,
        max_payload_size_in_session=max_payload_size_in_session,
        mean_payload_size_in_session=mean_payload_size_in_session,
        payload_size_zscore=payload_size_zscore,
        direction_flip_rate=direction_flip_rate,
        client_to_server_ratio=client_to_server_ratio,
        server_to_client_ratio=server_to_client_ratio,
        idle_gap_max_ms=idle_gap_max_ms,
        idle_gap_mean_ms=idle_gap_mean_ms,
    )

    combined: Dict[str, Any] = {}
    for key, val in app_features.items():
        combined[f"app_{key}"] = val
    for key, val in tp_features.items():
        combined[f"tp_{key}"] = val

    return combined
