"""
WebSocket session manager.
Handles session lifecycle, per-session state tracking, and structured JSONL logging.
Transport metadata is computed from session state and stored alongside each log entry
so that build_dataset.py can reconstruct both feature layers without replaying sessions.

Three feature layers are tracked per session:
  Application  — extracted from message content by the caller
  Transport    — timing / byte / rate metadata (this module)
  PCAP         — packet-level session statistics via PcapFeatureTracker
                 (mirrors what a Network Tap sees on encrypted TCP flows)
"""

import json
import math
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional

LOG_DIR = Path(__file__).parent.parent / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


class PcapFeatureTracker:
    """
    Real-time packet-level session statistics, mirroring what a Network Tap
    captures from encrypted TCP flows (no payload inspection required).

    In production, populate this from a live libpcap/AF_PACKET capture.
    In the WebSocket proxy, we derive equivalent statistics from message-level
    metadata: each WebSocket message ≈ one TCP segment with a PUSH flag.
    """

    def __init__(self) -> None:
        self.c2s_packets: int = 0
        self.s2c_packets: int = 0
        self.c2s_bytes: int = 0
        self.s2c_bytes: int = 0
        self.tcp_push_count: int = 1     # SYN counted at session start
        self._timestamps: List[float] = []
        self._prev_direction: Optional[str] = None
        self._direction_flips: int = 0
        self._last_c2s_ts: Optional[float] = None
        self._ack_delays: List[float] = []
        self._start_ts: Optional[float] = None

    def update(self, direction: str, payload_bytes: int, timestamp: float) -> None:
        """Call once per message to advance all packet statistics."""
        if self._start_ts is None:
            self._start_ts = timestamp

        if direction == "client_to_server":
            self.c2s_packets += 1
            self.c2s_bytes += payload_bytes
            self._last_c2s_ts = timestamp
        else:
            self.s2c_packets += 1
            self.s2c_bytes += payload_bytes
            if self._last_c2s_ts is not None:
                self._ack_delays.append(timestamp - self._last_c2s_ts)

        self.tcp_push_count += 1
        self._timestamps.append(timestamp)

        if self._prev_direction is not None and direction != self._prev_direction:
            self._direction_flips += 1
        self._prev_direction = direction

    def get_features(self, session_ended: bool = False) -> Dict[str, float]:
        """Return the 22 PCAP features matching the training dataset schema."""
        total = self.c2s_packets + self.s2c_packets
        total_bytes = self.c2s_bytes + self.s2c_bytes

        ts = self._timestamps
        iats = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)] if len(ts) > 1 else [0.0]
        n = len(iats)
        iat_mean = sum(iats) / n
        iat_var  = sum((x - iat_mean) ** 2 for x in iats) / max(n - 1, 1)
        iat_std  = math.sqrt(iat_var)
        s_iats   = sorted(iats)
        iat_p25  = s_iats[max(0, int(n * 0.25) - 1)]
        iat_p75  = s_iats[max(0, int(n * 0.75) - 1)]
        iat_p95  = s_iats[max(0, int(n * 0.95) - 1)]

        delays   = self._ack_delays or [0.0]
        ack_mean = sum(delays) / len(delays)
        ack_var  = sum((x - ack_mean) ** 2 for x in delays) / max(len(delays) - 1, 1)
        ack_std  = math.sqrt(ack_var)

        duration  = (ts[-1] - self._start_ts) if len(ts) >= 2 else 0.0
        flip_rate = (self._direction_flips / max(total - 1, 1)) if total > 1 else 0.0

        return {
            "total_packets":              float(total),
            "c2s_packets":                float(self.c2s_packets),
            "s2c_packets":                float(self.s2c_packets),
            "tcp_syn_count":              1.0,
            "tcp_fin_count":              1.0 if session_ended else 0.0,
            "tcp_push_count":             float(self.tcp_push_count),
            "c2s_bytes":                  float(self.c2s_bytes),
            "s2c_bytes":                  float(self.s2c_bytes),
            "total_bytes":                float(total_bytes),
            "byte_ratio_c2s":             float(self.c2s_bytes / max(total_bytes, 1)),
            "iat_mean_s":                 iat_mean,
            "iat_std_s":                  iat_std,
            "iat_p25_s":                  float(iat_p25),
            "iat_p75_s":                  float(iat_p75),
            "iat_p95_s":                  float(iat_p95),
            "iat_min_s":                  float(s_iats[0]),
            "iat_max_s":                  float(s_iats[-1]),
            "ack_delay_mean_s":           ack_mean,
            "ack_delay_std_s":            ack_std,
            "packet_direction_flip_rate": flip_rate,
            "tcp_segments_estimated":     float(self.tcp_push_count),
            "flow_duration_s":            duration,
        }


class SessionState:
    """Tracks quantitative state per session for transport-layer feature extraction."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.message_count: int = 0
        self.cumulative_bytes_sent: int = 0       # server → client
        self.cumulative_bytes_received: int = 0   # client → server
        self.last_message_time: Optional[float] = None
        self.log_path: Path = LOG_DIR / f"session_{session_id}.jsonl"
        self.pcap = PcapFeatureTracker()

    def snapshot_and_advance(
        self, direction: str, payload_bytes: int, timestamp: float
    ) -> Dict[str, Any]:
        """
        Capture a transport metadata snapshot BEFORE updating state,
        then advance the counters for the next message.
        Returns the snapshot dict to be embedded in the log entry.
        """
        time_since_prev_ms = (
            (timestamp - self.last_message_time) * 1000.0
            if self.last_message_time is not None
            else 0.0
        )

        snapshot = {
            "message_index_in_session": self.message_count,
            "time_since_previous_message_ms": round(time_since_prev_ms, 3),
            "session_message_count_so_far": self.message_count,
            "cumulative_bytes_sent": self.cumulative_bytes_sent,
            "cumulative_bytes_received": self.cumulative_bytes_received,
        }

        # Advance state
        self.message_count += 1
        self.last_message_time = timestamp
        if direction == "server_to_client":
            self.cumulative_bytes_sent += payload_bytes
        else:
            self.cumulative_bytes_received += payload_bytes

        # Update PCAP-layer session statistics
        self.pcap.update(direction, payload_bytes, timestamp)

        return snapshot


class WebSocketManager:
    """Manages active WebSocket sessions and writes structured JSONL logs."""

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionState] = {}

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())[:8]
        self._sessions[session_id] = SessionState(session_id)
        return session_id

    def remove_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def get_pcap_features(self, session_id: str) -> Optional[Dict[str, float]]:
        """Return current PCAP-layer features for an active session, or None."""
        session = self._sessions.get(session_id)
        return session.pcap.get_features() if session else None

    def log_message(
        self,
        session_id: str,
        raw_message: str,
        direction: str,          # "client_to_server" | "server_to_client"
        message_type: str = "text",
        created_by: str = "user",  # "user" | "mock_llm" | "system"
        label: str = "benign",
    ) -> Dict[str, Any]:
        """
        Build a log entry with all required fields and append it to the session JSONL file.
        Transport metadata is derived from session state — no semantic content is used.
        Returns the full log entry dict.
        """
        session = self._sessions.setdefault(session_id, SessionState(session_id))

        timestamp = time.time()
        payload_bytes = len(raw_message.encode("utf-8"))

        # Transport snapshot (no content inspection)
        transport_meta = session.snapshot_and_advance(direction, payload_bytes, timestamp)

        # Lightweight JSON detection (content-neutral: just checks parseability)
        contains_json = False
        try:
            json.loads(raw_message)
            contains_json = True
        except (json.JSONDecodeError, ValueError):
            pass

        # PCAP session features (current snapshot, updated by snapshot_and_advance above)
        pcap_features = session.pcap.get_features()

        entry: Dict[str, Any] = {
            "session_id": session_id,
            "message_id": str(uuid.uuid4()),
            "timestamp": timestamp,
            "direction": direction,
            "raw_message": raw_message,
            "label": label,
            "message_length_chars": len(raw_message),
            "payload_size_bytes": payload_bytes,
            "contains_json": contains_json,
            "message_type": message_type,
            "created_by": created_by,
            # Transport metadata fields (stored for dataset reconstruction)
            **transport_meta,
            # PCAP-layer session snapshot (packet-level statistics, no payload)
            "pcap_session": pcap_features,
        }

        with open(session.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return entry
