"""
state_manager.py — IH-ARP System
==================================
Tier 1: Fast, stateful heuristic engine.

Maintains a dynamic IP→MAC binding cache with per-IP packet statistics.
Applies rule-based heuristics *before* the ML layer, short-circuiting obvious
attacks at near-zero computational cost.

Key improvements over referenced papers:
  * Stateless analysis gap (Papers 1–4): Tracks request/reply ratios, MAC
    history, and temporal rates per IP — enabling detection of ARP floods and
    MAC flapping that purely stateless ML pipelines miss.
  * Concept drift (Papers 1 & 2): Implements a soft "TTL" approach so that
    legitimate binding changes (device reboots, DHCP renewals) age out without
    triggering a false alarm after a configurable grace period.
"""

import time
import threading
from typing import Optional, Dict, Any, Tuple
from collections import defaultdict


# ── Constants ──────────────────────────────────────────────────────────────────
BINDING_TTL_SECONDS: float = 300.0      # How long before a binding is considered stale
MAC_CHANGE_GRACE: int       = 2         # Allow up to N MAC changes before flagging
FLOOD_THRESHOLD: float      = 50.0      # Packets/second considered a flood
REPLY_WITHOUT_REQUEST_LIMIT = 5         # Unsolicited replies before flagging


class StateManager:
    """
    Thread-safe IP→MAC binding cache with integrated heuristic anomaly scoring.
    """

    def __init__(
        self,
        binding_ttl: float = BINDING_TTL_SECONDS,
        mac_change_grace: int = MAC_CHANGE_GRACE,
        flood_threshold: float = FLOOD_THRESHOLD,
    ):
        self._binding_ttl     = binding_ttl
        self._mac_grace       = mac_change_grace
        self._flood_threshold = flood_threshold

        # ip → {current_mac, mac_history, req_count, reply_count,
        #         unsolicited_reply_count, mac_change_count,
        #         first_ts, last_ts, packet_count}
        self._table: Dict[str, Dict[str, Any]] = {}
        self._lock  = threading.Lock()

        # Track which IPs have sent ARP Requests (so we can spot unsolicited replies)
        self._pending_requests: Dict[str, set] = defaultdict(set)  # dst_ip → set of src_ips

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_snapshot(self, ip: str) -> Optional[Dict[str, Any]]:
        """Return a copy of the state record for *ip*, or None if unseen."""
        with self._lock:
            entry = self._table.get(ip)
            if entry is None:
                return None
            return dict(entry, mac_history=set(entry["mac_history"]))

    def update_and_check(
        self, src_ip: str, src_mac: str, dst_ip: str, op: int, ts: float
    ) -> Tuple[bool, str]:
        """
        Update the state table for this packet and apply all Tier-1 heuristics.

        Returns
        -------
        (is_suspicious: bool, reason: str)
        """
        with self._lock:
            # Track who is requesting what (for unsolicited reply detection)
            if op == 1:   # ARP Request
                self._pending_requests[dst_ip].add(src_ip)

            # --- Initialise or retrieve entry ---
            if src_ip not in self._table:
                self._table[src_ip] = {
                    "current_mac":             src_mac,
                    "mac_history":             {src_mac},
                    "req_count":               0,
                    "reply_count":             0,
                    "unsolicited_reply_count": 0,
                    "mac_change_count":        0,
                    "first_ts":                ts,
                    "last_ts":                 ts,
                    "packet_count":            0,
                }

            entry = self._table[src_ip]

            # --- Heuristic 1: MAC flapping ---
            current_mac = entry["current_mac"]
            if src_mac != current_mac:
                # Check if the previous binding has expired (device rebooted legitimately)
                age = ts - entry["last_ts"]
                if age < self._binding_ttl:
                    entry["mac_change_count"] += 1
                    if entry["mac_change_count"] > self._mac_grace:
                        self._flush_entry(src_ip, src_mac, ts)
                        return True, (
                            f"MAC FLAPPING: IP {src_ip} rapidly changed MAC "
                            f"{current_mac} → {src_mac} "
                            f"({entry['mac_change_count']} changes)"
                        )
                else:
                    # Binding is stale — treat as new (legitimate DHCP renewal)
                    entry["mac_change_count"] = 0

                entry["current_mac"] = src_mac
                entry["mac_history"].add(src_mac)

            # --- Heuristic 2: Unsolicited ARP Reply (Gratuitous ARP attack) ---
            if op == 2:   # ARP Reply
                requesters = self._pending_requests.get(src_ip, set())
                if dst_ip not in requesters:
                    entry["unsolicited_reply_count"] += 1
                    if entry["unsolicited_reply_count"] > REPLY_WITHOUT_REQUEST_LIMIT:
                        return True, (
                            f"UNSOLICITED REPLY: {src_ip} ({src_mac}) keeps sending "
                            f"unrequested ARP replies ({entry['unsolicited_reply_count']}x). "
                            f"Likely gratuitous ARP / MitM."
                        )
                else:
                    # Legitimate reply — clear the pending request
                    requesters.discard(src_ip)

            # --- Heuristic 3: ARP Flood detection ---
            elapsed = max(ts - entry["first_ts"], 1e-9)
            entry["packet_count"] += 1
            rate = entry["packet_count"] / elapsed
            if rate > self._flood_threshold:
                return True, (
                    f"ARP FLOOD: {src_ip} ({src_mac}) sending "
                    f"{rate:.1f} pkts/sec (threshold={self._flood_threshold})"
                )

            # --- Update counters ---
            if op == 1:
                entry["req_count"] += 1
            else:
                entry["reply_count"] += 1
            entry["last_ts"] = ts

            return False, "OK"

    def cleanup_stale_entries(self) -> int:
        """
        Remove entries older than binding_ttl.  Call periodically (e.g., every 60s).
        Returns the number of entries removed.
        """
        now = time.time()
        with self._lock:
            stale = [ip for ip, e in self._table.items()
                     if (now - e["last_ts"]) > self._binding_ttl]
            for ip in stale:
                del self._table[ip]
            return len(stale)

    def current_bindings(self) -> Dict[str, str]:
        """Return a clean ip→mac mapping for display."""
        with self._lock:
            return {ip: e["current_mac"] for ip, e in self._table.items()}

    # ── Private ────────────────────────────────────────────────────────────────

    def _flush_entry(self, ip: str, new_mac: str, ts: float) -> None:
        """Reset an entry after confirmed MAC flapping."""
        self._table[ip] = {
            "current_mac":             new_mac,
            "mac_history":             {new_mac},
            "req_count":               0,
            "reply_count":             0,
            "unsolicited_reply_count": 0,
            "mac_change_count":        0,
            "first_ts":                ts,
            "last_ts":                 ts,
            "packet_count":            1,
        }
