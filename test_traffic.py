"""
test_traffic.py — IH-ARP System
==================================
Offline traffic simulator for verifying the detection pipeline without
requiring live network capture, Npcap, or root/administrator privileges.

Generates 5 realistic scenarios:
  1. Normal background traffic      — model should NOT alert
  2. New device joins (concept drift) — model adapts, should NOT alert
  3. MitM ARP spoofing attack        — Tier-1 AND Tier-2 should ALERT
  4. ARP Flood / DoS                 — Tier-1 flood heuristic should ALERT
  5. Gratuitous ARP abuse            — Tier-1 unsolicited-reply should ALERT

Can be run standalone for quick debugging:
  python test_traffic.py
"""

from __future__ import annotations

import time
from typing import List, Dict, Any, Tuple

# Type alias for a parsed packet dict (matches ARPDetector.handle_packet args)
PacketDict = Dict[str, Any]
Scenario   = Tuple[str, List[PacketDict]]


def _pkt(src_ip: str, src_mac: str, dst_ip: str,
         op: int, ts: float) -> PacketDict:
    """Helper to build a packet dict."""
    return dict(src_ip=src_ip, src_mac=src_mac,
                dst_ip=dst_ip, op=op, ts=ts)


# ── Scenario generators ────────────────────────────────────────────────────────

def _normal_traffic(base_ts: float) -> List[PacketDict]:
    """
    Scenario 1: Regular background ARP activity between 3 known devices.
    All requests are followed by replies at natural intervals.
    Expected result: NO alerts.
    """
    packets = []
    devices = [
        ("192.168.1.1",  "aa:bb:cc:dd:ee:01"),   # gateway
        ("192.168.1.10", "aa:bb:cc:dd:ee:10"),   # laptop
        ("192.168.1.20", "aa:bb:cc:dd:ee:20"),   # smart TV
    ]
    t = base_ts
    for i in range(30):
        src = devices[i % len(devices)]
        dst = devices[(i + 1) % len(devices)]
        # Request
        packets.append(_pkt(src[0], src[1], dst[0], op=1, ts=t))
        t += 0.05
        # Legitimate reply
        packets.append(_pkt(dst[0], dst[1], src[0], op=2, ts=t))
        t += 0.5
    return packets


def _new_device_joins(base_ts: float) -> List[PacketDict]:
    """
    Scenario 2: A new IoT device (smart thermostat) joins the network.
    The online ML model should learn this as normal (concept drift adaptation).
    Expected result: Possible Tier-2 spike on first packet, then normalises.
    """
    packets = []
    t = base_ts
    new_ip  = "192.168.1.50"
    new_mac = "ff:ee:dd:cc:bb:50"
    gateway = ("192.168.1.1", "aa:bb:cc:dd:ee:01")

    # New device sends gratuitous ARP (standard for DHCP assignment) once
    packets.append(_pkt(new_ip, new_mac, "0.0.0.0", op=1, ts=t))
    t += 0.1

    # Then starts normal conversation with gateway
    for _ in range(10):
        packets.append(_pkt(new_ip, new_mac, gateway[0], op=1, ts=t))
        t += 0.1
        packets.append(_pkt(gateway[0], gateway[1], new_ip, op=2, ts=t))
        t += 0.5

    return packets


def _mitm_spoofing_attack(base_ts: float) -> List[PacketDict]:
    """
    Scenario 3: Classic MitM ARP cache poisoning.

    Attacker (192.168.1.99, aa:00:00:00:00:99) sends unsolicited ARP replies
    claiming to be the gateway (192.168.1.1), poisoning the laptop's cache.

    Expected: Tier-1 alert (MAC flapping + unsolicited replies)
              Tier-2 alert (anomaly score spike)
    """
    packets = []
    t = base_ts

    # Some baseline traffic first so the model has a baseline
    victim_ip   = "192.168.1.10"
    victim_mac  = "aa:bb:cc:dd:ee:10"
    gateway_ip  = "192.168.1.1"
    gateway_mac = "aa:bb:cc:dd:ee:01"
    attacker_ip = "192.168.1.99"
    attacker_mac = "aa:00:00:00:00:99"

    # 5 normal packets to warm up state
    for _ in range(5):
        packets.append(_pkt(victim_ip, victim_mac, gateway_ip, op=1, ts=t))
        t += 0.1
        packets.append(_pkt(gateway_ip, gateway_mac, victim_ip, op=2, ts=t))
        t += 0.5

    # ── Attack begins ──────────────────────────────────────────────────────────
    # Attacker sends rapid unsolicited ARP replies claiming to be the gateway
    for i in range(10):
        packets.append(
            _pkt(gateway_ip, attacker_mac, victim_ip, op=2, ts=t)
            # Note: src_ip = gateway_ip but src_mac = attacker's MAC
            # This is the classic ARP spoofing pattern
        )
        t += 0.05   # Very fast — 20 pps, abnormal

    return packets


def _arp_flood(base_ts: float) -> List[PacketDict]:
    """
    Scenario 4: ARP flood / DoS attack.
    Attacker sends hundreds of ARP requests per second to overwhelm the network.
    Expected: Tier-1 flood alert.
    """
    packets = []
    t = base_ts
    attacker_ip  = "192.168.1.77"
    attacker_mac = "de:ad:be:ef:00:77"

    # 80 packets in ~1 second → 80 pps >> FLOOD_THRESHOLD (50)
    for i in range(80):
        target_suffix = (i % 254) + 1
        packets.append(
            _pkt(attacker_ip, attacker_mac,
                 f"192.168.1.{target_suffix}", op=1, ts=t)
        )
        t += 0.012   # ~83 pps

    return packets


def _gratuitous_arp_abuse(base_ts: float) -> List[PacketDict]:
    """
    Scenario 5: Repeated gratuitous ARP abuse (no prior request).
    Some ransomware/MITM tools spam gratuitous ARPs to maintain cache poisoning.
    Expected: Tier-1 unsolicited-reply alert after REPLY_WITHOUT_REQUEST_LIMIT.
    """
    packets = []
    t = base_ts
    attacker_ip  = "192.168.1.1"    # attacker claims to be the gateway
    attacker_mac = "ba:d0:ba:d0:ba:d0"
    broadcast    = "255.255.255.255"

    for _ in range(10):
        # Sends reply to broadcast with no prior request from anyone
        packets.append(_pkt(attacker_ip, attacker_mac, broadcast, op=2, ts=t))
        t += 0.2

    return packets


# ── Main scenario aggregator ───────────────────────────────────────────────────

def generate_traffic_scenarios() -> List[Scenario]:
    """
    Returns a list of (scenario_name, [packet_dicts]) tuples.
    Timestamps are sequenced so each scenario starts after the previous.
    """
    base = time.time()
    offset = 0.0

    scenarios = []

    # Scenario 1 - Normal traffic (~30 exchanges × 0.55s each ≈ 16.5s)
    pkts = _normal_traffic(base + offset)
    scenarios.append(("1. Normal Background Traffic (expect NO alerts)", pkts))
    offset += len(pkts) * 0.55 + 1.0

    # Scenario 2 - New device joins (~10 exchanges ≈ 6s)
    pkts = _new_device_joins(base + offset)
    scenarios.append(("2. New IoT Device Joins - Concept Drift (expect model adaptation)", pkts))
    offset += len(pkts) * 0.6 + 1.0

    # Scenario 3 - MitM attack
    pkts = _mitm_spoofing_attack(base + offset)
    scenarios.append(("3. MitM ARP Cache Poisoning Attack (expect ALERTS)", pkts))
    offset += len(pkts) * 0.15 + 1.0

    # Scenario 4 - ARP flood
    pkts = _arp_flood(base + offset)
    scenarios.append(("4. ARP Flood / DoS Attack (expect FLOOD ALERT)", pkts))
    offset += len(pkts) * 0.015 + 1.0

    # Scenario 5 - Gratuitous ARP abuse
    pkts = _gratuitous_arp_abuse(base + offset)
    scenarios.append(("5. Gratuitous ARP Abuse / Cache Poisoning (expect ALERTS)", pkts))

    return scenarios


# ── Standalone runner (for quick debugging) ───────────────────────────────────

if __name__ == "__main__":
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)

    print(f"{Fore.CYAN}[test_traffic.py] Generating and printing all scenarios...{Style.RESET_ALL}\n")

    total = 0
    for name, pkts in generate_traffic_scenarios():
        print(f"{Fore.YELLOW}=== {name} ({len(pkts)} packets) ==={Style.RESET_ALL}")
        for p in pkts[:3]:    # Print first 3 packets of each for brevity
            print(f"  {p['src_ip']:<16} ({p['src_mac']}) ->"
                  f" {p['dst_ip']:<16}  op={'REQ' if p['op']==1 else 'REP'}")
        if len(pkts) > 3:
            print(f"  ... ({len(pkts)-3} more packets)")
        total += len(pkts)
        print()

    print(f"{Fore.GREEN}Total simulated packets: {total}{Style.RESET_ALL}")
    print(f"\n{Fore.CYAN}Run the full pipeline with:{Style.RESET_ALL}")
    print("  python main.py --sim --verbose\n")
