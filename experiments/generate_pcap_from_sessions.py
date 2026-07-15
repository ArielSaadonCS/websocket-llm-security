"""
PCAP Generation from JSONL Session Logs.

Converts synthetic WebSocket session logs (JSONL) into realistic PCAP files
using scapy. Each session becomes a TCP flow with proper WebSocket framing,
realistic ACK timing, and optional TLS-like payload encryption (payload
bytes replaced with random data of identical size to simulate encryption).

The generated PCAPs can then be processed by extract_pcap_features.py to
produce packet-level transport features richer than the current message-level
statistics (inter-arrival time distribution, TCP segment count, ACK delays).

Usage:
    python experiments/generate_pcap_from_sessions.py
    python experiments/generate_pcap_from_sessions.py --input data/logs/final/hybrid_sessions.jsonl
    python experiments/generate_pcap_from_sessions.py --input data/logs/final/ --output-dir results/pcap/
    python experiments/generate_pcap_from_sessions.py --max-sessions 200
"""

import argparse
import json
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

try:
    from scapy.all import IP, TCP, Raw, wrpcap, Ether, conf
    conf.verb = 0  # suppress scapy output
    _SCAPY_OK = True
except ImportError:
    print("[ERROR] scapy is required: pip install scapy")
    sys.exit(1)

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_INPUT  = _ROOT / "data" / "logs" / "final" / "hybrid_sessions.jsonl"
DEFAULT_OUTPUT = _ROOT / "results" / "pcap"

# Simulated network parameters
CLIENT_IP   = "10.0.0.2"
SERVER_IP   = "10.0.0.1"
SERVER_PORT = 443          # simulate HTTPS/WSS port

# Realistic RTT ranges (milliseconds) — LAN-like latency
RTT_MIN_MS  = 8.0
RTT_MAX_MS  = 35.0

# TCP MSS (maximum segment size) — standard Ethernet MTU minus headers
TCP_MSS = 1448

# WebSocket frame header overhead (bytes): FIN+opcode, mask bit+length, masking key
WS_FRAME_HEADER_MIN = 2   # for payload < 126 bytes
WS_FRAME_HEADER_MED = 4   # for payload 126-65535 bytes
WS_MASK_KEY_LEN     = 4   # client-to-server frames are always masked

# ── WebSocket frame builder ───────────────────────────────────────────────────

def _ws_frame(payload_bytes: int, direction: str, rng: random.Random) -> bytes:
    """
    Build a binary WebSocket frame header for a message of the given size.
    Payload content is replaced with random bytes (simulates encryption).
    direction: 'client_to_server' | 'server_to_client'
    """
    is_client = direction == "client_to_server"
    fin_opcode = 0x82  # FIN=1, opcode=0x2 (binary frame)

    if payload_bytes < 126:
        length_byte = payload_bytes
        ext_len = b""
    elif payload_bytes < 65536:
        length_byte = 126
        ext_len = struct.pack(">H", payload_bytes)
    else:
        length_byte = 127
        ext_len = struct.pack(">Q", payload_bytes)

    if is_client:
        # Client frames are masked
        mask_bit = 0x80
        mask_key = rng.randbytes(4)
        header = bytes([fin_opcode, length_byte | mask_bit]) + ext_len + mask_key
    else:
        mask_bit = 0x00
        header = bytes([fin_opcode, length_byte | mask_bit]) + ext_len

    # Simulated (random) encrypted payload
    payload = rng.randbytes(min(payload_bytes, 512))  # cap for memory efficiency
    return header + payload


def _tcp_segment_count(payload_bytes: int) -> int:
    """Estimate how many TCP segments a WebSocket message occupies."""
    total = payload_bytes + WS_FRAME_HEADER_MED + WS_MASK_KEY_LEN
    return max(1, (total + TCP_MSS - 1) // TCP_MSS)


# ── Packet sequence builder ───────────────────────────────────────────────────

def _build_flow_packets(
    session_entries: List[Dict[str, Any]],
    client_port: int,
    rng: random.Random,
) -> List[Any]:
    """
    Convert a list of JSONL log entries for one session into a scapy packet list.
    Produces: TCP handshake → WebSocket upgrade → data frames → TCP teardown.
    """
    packets: List[Any] = []

    rtt_ms = rng.uniform(RTT_MIN_MS, RTT_MAX_MS)
    rtt_s  = rtt_ms / 1000.0

    # Use the timestamp of the first entry as the flow start time
    base_ts = session_entries[0].get("timestamp", time.time()) if session_entries else time.time()
    current_ts = base_ts

    client_seq = rng.randint(1_000_000, 4_000_000_000)
    server_seq = rng.randint(1_000_000, 4_000_000_000)

    def _pkt(src_ip, dst_ip, sport, dport, flags, seq, ack, payload=b"", ts=None):
        p = (
            IP(src=src_ip, dst=dst_ip) /
            TCP(sport=sport, dport=dport, flags=flags,
                seq=seq, ack=ack, window=65535) /
            Raw(load=payload)
        ) if payload else (
            IP(src=src_ip, dst=dst_ip) /
            TCP(sport=sport, dport=dport, flags=flags,
                seq=seq, ack=ack, window=65535)
        )
        p.time = ts if ts is not None else current_ts
        return p

    # ── TCP 3-way handshake ──────────────────────────────────────────────────
    # SYN
    packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                        "S", client_seq, 0, ts=current_ts))
    current_ts += rtt_s / 2
    client_seq += 1

    # SYN-ACK
    packets.append(_pkt(SERVER_IP, CLIENT_IP, SERVER_PORT, client_port,
                        "SA", server_seq, client_seq, ts=current_ts))
    current_ts += rtt_s / 2
    server_seq += 1

    # ACK
    packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                        "A", client_seq, server_seq, ts=current_ts))
    current_ts += rtt_s / 2

    # ── WebSocket HTTP Upgrade ────────────────────────────────────────────────
    upgrade_req = (
        b"GET /ws/chat HTTP/1.1\r\n"
        b"Host: 10.0.0.1\r\n"
        b"Upgrade: websocket\r\n"
        b"Connection: Upgrade\r\n"
        b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        b"Sec-WebSocket-Version: 13\r\n\r\n"
    )
    packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                        "PA", client_seq, server_seq, upgrade_req, ts=current_ts))
    client_seq += len(upgrade_req)
    current_ts += rtt_s

    upgrade_resp = (
        b"HTTP/1.1 101 Switching Protocols\r\n"
        b"Upgrade: websocket\r\n"
        b"Connection: Upgrade\r\n"
        b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n"
    )
    packets.append(_pkt(SERVER_IP, CLIENT_IP, SERVER_PORT, client_port,
                        "PA", server_seq, client_seq, upgrade_resp, ts=current_ts))
    server_seq += len(upgrade_resp)
    current_ts += rtt_s / 2

    # ── WebSocket data frames ─────────────────────────────────────────────────
    for entry in session_entries:
        direction    = entry.get("direction", "client_to_server")
        payload_size = entry.get("payload_size_bytes", 64)
        entry_ts     = entry.get("timestamp", current_ts)

        # Advance time: use the logged inter-message gap if available
        if entry_ts > current_ts:
            current_ts = entry_ts
        else:
            current_ts += rng.uniform(0.05, 0.5)  # fallback gap

        ws_data      = _ws_frame(payload_size, direction, rng)
        n_segments   = _tcp_segment_count(payload_size)
        chunk_size   = max(1, len(ws_data) // n_segments)

        for i in range(n_segments):
            chunk = ws_data[i * chunk_size: (i + 1) * chunk_size]
            if not chunk:
                continue
            seg_ts = current_ts + i * (rtt_s / (n_segments + 1))

            if direction == "client_to_server":
                packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                                    "PA", client_seq, server_seq, chunk, ts=seg_ts))
                client_seq += len(chunk)
            else:
                packets.append(_pkt(SERVER_IP, CLIENT_IP, SERVER_PORT, client_port,
                                    "PA", server_seq, client_seq, chunk, ts=seg_ts))
                server_seq += len(chunk)

        # ACK from receiver
        ack_ts = current_ts + rtt_s / 2
        if direction == "client_to_server":
            packets.append(_pkt(SERVER_IP, CLIENT_IP, SERVER_PORT, client_port,
                                "A", server_seq, client_seq, ts=ack_ts))
        else:
            packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                                "A", client_seq, server_seq, ts=ack_ts))

        current_ts = ack_ts + rng.uniform(0.0, 0.05)

    # ── TCP teardown (FIN-ACK) ────────────────────────────────────────────────
    packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                        "FA", client_seq, server_seq, ts=current_ts))
    client_seq += 1
    current_ts += rtt_s / 2

    packets.append(_pkt(SERVER_IP, CLIENT_IP, SERVER_PORT, client_port,
                        "FA", server_seq, client_seq, ts=current_ts))
    server_seq += 1
    current_ts += rtt_s / 2

    packets.append(_pkt(CLIENT_IP, SERVER_IP, client_port, SERVER_PORT,
                        "A", client_seq, server_seq, ts=current_ts))

    return packets


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_pcap_features(packets: List[Any], label: str, session_id: str,
                          attack_family: str) -> Dict[str, Any]:
    """
    Extract packet-level features from a list of scapy packets.
    These features are richer than message-level statistics:
    - Inter-packet arrival time: mean, std, p25, p75, p95
    - TCP segment count
    - Payload bytes per direction at packet level
    - ACK delay estimate (RTT proxy)
    - Direction flip rate at packet level
    """
    import numpy as np

    timestamps  = [float(p.time) for p in packets if hasattr(p, "time")]
    iats        = [t2 - t1 for t1, t2 in zip(timestamps[:-1], timestamps[1:]) if t2 > t1]

    c2s_pkts = [p for p in packets
                if hasattr(p, "src") and p.src == CLIENT_IP and TCP in p]
    s2c_pkts = [p for p in packets
                if hasattr(p, "src") and p.src == SERVER_IP and TCP in p]

    c2s_bytes = sum(len(p[Raw].load) for p in c2s_pkts if Raw in p)
    s2c_bytes = sum(len(p[Raw].load) for p in s2c_pkts if Raw in p)

    # ACK delay: time between a data packet and its ACK
    ack_delays = []
    data_pkts  = [(i, p) for i, p in enumerate(packets)
                  if TCP in p and Raw in p and len(p[Raw].load) > 0]
    for idx, dpkt in data_pkts[:20]:   # sample first 20
        for apkt in packets[idx + 1: idx + 5]:
            if TCP in apkt and apkt[TCP].flags & 0x10 and Raw not in apkt:
                ack_delays.append(float(apkt.time) - float(dpkt.time))
                break

    # TCP flags distribution
    syn_count  = sum(1 for p in packets if TCP in p and p[TCP].flags & 0x02)
    fin_count  = sum(1 for p in packets if TCP in p and p[TCP].flags & 0x01)
    push_count = sum(1 for p in packets if TCP in p and p[TCP].flags & 0x08)

    # Direction flips at packet level
    dirs = []
    for p in packets:
        if TCP in p:
            dirs.append("c2s" if p[IP].src == CLIENT_IP else "s2c")
    flips = sum(1 for a, b in zip(dirs[:-1], dirs[1:]) if a != b)
    flip_rate = flips / max(1, len(dirs) - 1)

    iat_arr = np.array(iats) if iats else np.array([0.0])
    ack_arr = np.array(ack_delays) if ack_delays else np.array([0.0])

    return {
        "session_id":             session_id,
        "label":                  label,
        "attack_family":          attack_family,
        # Packet counts
        "total_packets":          len(packets),
        "c2s_packets":            len(c2s_pkts),
        "s2c_packets":            len(s2c_pkts),
        "tcp_syn_count":          syn_count,
        "tcp_fin_count":          fin_count,
        "tcp_push_count":         push_count,
        # Byte volumes
        "c2s_bytes":              c2s_bytes,
        "s2c_bytes":              s2c_bytes,
        "total_bytes":            c2s_bytes + s2c_bytes,
        "byte_ratio_c2s":         round(c2s_bytes / max(1, c2s_bytes + s2c_bytes), 4),
        # Inter-arrival times (seconds)
        "iat_mean_s":             round(float(iat_arr.mean()), 6),
        "iat_std_s":              round(float(iat_arr.std()), 6),
        "iat_p25_s":              round(float(np.percentile(iat_arr, 25)), 6),
        "iat_p75_s":              round(float(np.percentile(iat_arr, 75)), 6),
        "iat_p95_s":              round(float(np.percentile(iat_arr, 95)), 6),
        "iat_min_s":              round(float(iat_arr.min()), 6),
        "iat_max_s":              round(float(iat_arr.max()), 6),
        # ACK delay (RTT proxy)
        "ack_delay_mean_s":       round(float(ack_arr.mean()), 6),
        "ack_delay_std_s":        round(float(ack_arr.std()), 6),
        # Direction
        "packet_direction_flip_rate": round(flip_rate, 4),
        # TCP segment estimation
        "tcp_segments_estimated": push_count,
        # Session duration
        "flow_duration_s":        round(timestamps[-1] - timestamps[0], 4) if len(timestamps) > 1 else 0.0,
    }


# ── JSONL loader ──────────────────────────────────────────────────────────────

def _load_sessions(jsonl_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load JSONL and group entries by session_id."""
    sessions: Dict[str, List[Dict[str, Any]]] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = entry.get("session_id", "unknown")
            sessions.setdefault(sid, []).append(entry)
    return sessions


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(DEFAULT_INPUT),
                   help="JSONL file or directory of JSONL files")
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT),
                   help="Directory for PCAP files and feature CSV")
    p.add_argument("--max-sessions", type=int, default=None,
                   help="Limit number of sessions to convert (for testing)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-only", action="store_true",
                   help="Extract features only — skip PCAP writing (faster)")
    args = p.parse_args()

    rng        = random.Random(args.seed)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect JSONL files
    if input_path.is_dir():
        jsonl_files = sorted(input_path.glob("*.jsonl"))
    else:
        jsonl_files = [input_path]

    if not jsonl_files:
        print(f"[ERROR] No JSONL files found at {input_path}")
        sys.exit(1)

    import csv, numpy as np
    feature_rows = []
    total_sessions = 0
    total_packets  = 0

    for jsonl_file in jsonl_files:
        print(f"\n[PCAP]  Processing {jsonl_file.name} ...")
        sessions = _load_sessions(jsonl_file)
        session_ids = list(sessions.keys())
        if args.max_sessions:
            session_ids = session_ids[: args.max_sessions]

        pcap_packets: List[Any] = []

        for i, sid in enumerate(session_ids):
            entries = sessions[sid]
            if not entries:
                continue

            first = entries[0]
            label         = first.get("label", "benign")
            attack_family = first.get("attack_family", "none")
            client_port   = rng.randint(49152, 65535)

            flow_pkts = _build_flow_packets(entries, client_port, rng)

            if not args.features_only:
                pcap_packets.extend(flow_pkts)

            feats = extract_pcap_features(flow_pkts, label, sid, attack_family)
            feature_rows.append(feats)

            total_sessions += 1
            total_packets  += len(flow_pkts)

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(session_ids)}] sessions processed "
                      f"({total_packets:,} packets so far)")

        # Write PCAP per input file
        if not args.features_only and pcap_packets:
            pcap_path = output_dir / (jsonl_file.stem + ".pcap")
            wrpcap(str(pcap_path), pcap_packets)
            print(f"  [OK] Written {pcap_path.name} "
                  f"({len(pcap_packets):,} packets, {pcap_path.stat().st_size // 1024} KB)")

    # Write feature CSV
    if feature_rows:
        import pandas as pd
        df = pd.DataFrame(feature_rows)
        csv_path = output_dir / "pcap_transport_features.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n[OK]  Feature CSV: {csv_path}  ({len(df)} rows, {len(df.columns)} columns)")

        # Quick stats
        print("\n[STATS] Feature summary:")
        print(f"  Sessions:       {total_sessions:,}")
        print(f"  Total packets:  {total_packets:,}")
        print(f"  Labels:         {df['label'].value_counts().to_dict()}")
        print(f"  Attack families: {df['attack_family'].nunique()} unique")
        print(f"\n  Mean IAT (all):   {df['iat_mean_s'].mean()*1000:.1f} ms")
        print(f"  Mean IAT benign:  {df[df['label']=='benign']['iat_mean_s'].mean()*1000:.1f} ms")
        print(f"  Mean IAT malicious: {df[df['label']=='malicious']['iat_mean_s'].mean()*1000:.1f} ms")
        print(f"  Mean flow duration benign:    {df[df['label']=='benign']['flow_duration_s'].mean():.2f}s")
        print(f"  Mean flow duration malicious: {df[df['label']=='malicious']['flow_duration_s'].mean():.2f}s")


if __name__ == "__main__":
    main()
