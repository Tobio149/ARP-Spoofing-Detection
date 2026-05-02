"""
feature_extractor.py — IH-ARP System
======================================
Computes lightweight, stateless features from a single ARP packet and the
current StateManager snapshot.  All features are O(1) to compute, ensuring
zero impact on real-time packet latency.

Addresses paper gaps:
  * Complexity vs Accuracy — only 7 numerically-stable features kept.
  * Real-time data analysis — no aggregation windows requiring buffered storage.
"""

import time
from typing import Dict, Any


def extract(packet_info: Dict[str, Any], state_snapshot: Dict[str, Any]) -> Dict[str, float]:
    """
    Build a feature vector from a parsed ARP packet and its current state entry.

    Parameters
    ----------
    packet_info : dict
        Keys: src_ip, src_mac, dst_ip, op (1=request, 2=reply), ts
    state_snapshot : dict
        The current StateManager record for src_ip (may be None if first seen).

    Returns
    -------
    dict[str, float]
        A feature dict ready for River's online learners.
    """
    now = packet_info["ts"]
    op  = packet_info["op"]        # 1 = request, 2 = reply

    if state_snapshot is None:
        # Brand-new IP, no history at all
        return {
            "is_reply":            float(op == 2),
            "is_request":          float(op == 1),
            "inter_arrival_time":  0.0,         # unknown — benign default
            "req_reply_ratio":     1.0,          # assume balanced
            "unique_mac_count":    1.0,
            "mac_change":          0.0,
            "rate_per_sec":        0.0,
        }

    last_ts      = state_snapshot.get("last_ts", now)
    req_count    = state_snapshot.get("req_count", 0)
    reply_count  = state_snapshot.get("reply_count", 0)
    mac_history  = state_snapshot.get("mac_history", set())
    known_mac    = state_snapshot.get("current_mac")

    # --- Feature 1 & 2: Packet direction ---
    is_reply   = float(op == 2)
    is_request = float(op == 1)

    # --- Feature 3: Inter-arrival time (seconds) ---
    inter_arrival = max(now - last_ts, 1e-9)

    # --- Feature 4: Running request/reply ratio ---
    total = req_count + reply_count + 1  # +1 for current packet
    if op == 1:
        cur_req = req_count + 1
        cur_rep = reply_count
    else:
        cur_req = req_count
        cur_rep = reply_count + 1

    req_reply_ratio = (cur_req / total) if total > 0 else 1.0

    # --- Feature 5: Number of unique MACs claiming this IP ---
    updated_macs = mac_history | {packet_info["src_mac"]}
    unique_mac_count = float(len(updated_macs))

    # --- Feature 6: MAC has changed from previously seen binding ---
    mac_change = 0.0
    if known_mac and packet_info["src_mac"] != known_mac:
        mac_change = 1.0

    # --- Feature 7: Approximate instantaneous rate (pkts/sec) ---
    rate = 1.0 / inter_arrival   # packets per second for this flow

    return {
        "is_reply":           is_reply,
        "is_request":         is_request,
        "inter_arrival_time": inter_arrival,
        "req_reply_ratio":    req_reply_ratio,
        "unique_mac_count":   unique_mac_count,
        "mac_change":         mac_change,
        "rate_per_sec":       min(rate, 1_000.0),   # cap to avoid extreme outliers
    }
