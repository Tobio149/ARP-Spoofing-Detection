"""
main.py — IH-ARP System
=========================
Entry point for the Intelligent Hybrid ARP Spoofing Detection System.

Architecture (3-Tier):
  Tier 1 │ StateManager    — stateful heuristic engine (O(1) rule-based)
  Tier 2 │ OnlineMLEngine  — River HalfSpaceTrees incremental anomaly scoring
  Tier 3 │ OnlineMLEngine  — on-demand XAI (only triggered on anomalies)

Usage (Live Capture):
  # Windows (requires Npcap):
  python main.py --iface "Wi-Fi"

  # Linux (requires root):
  sudo python main.py --iface eth0

  # Offline / simulation mode (no root, no Npcap):
  python main.py --sim

Addresses paper gaps:
  * Real-time processing: BPF filter "arp" ensures only ARP frames wake the
    CPU — all non-ARP traffic is filtered in-kernel at zero Python cost.
  * Concept drift: Model updates on every packet inline in the sniffer callback.
  * Explainability latency: XAI explanation generated only on positive alerts.
  * Broad attack scope: Detects MitM spoofing, ARP floods, gratuitous ARP
    abuse, and MAC flapping — covering gaps left by single-method papers.
"""

from __future__ import annotations

import argparse
import sys
import time
import threading
from typing import Optional

from colorama import Fore, Style, init as colorama_init

from state_manager import StateManager
from online_ml_engine import OnlineMLEngine
from feature_extractor import extract

# ── Optional Scapy import (graceful fallback to sim mode) ─────────────────────
try:
    from scapy.all import sniff, ARP, Ether
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

colorama_init(autoreset=True)

BANNER = r"""
  ___  ____        _    ____  ____
 |_ _||  _ \      / \  |  _ \|  _ \
  | | | |_) |    / _ \ | |_) | |_) |
  | | |  __/    / ___ \|  _ <|  __/
 |___||_|      /_/   \_\_| \_\_|

  Intelligent Hybrid ARP Spoofing Detection
  Tier1: Heuristics | Tier2: Online ML | Tier3: On-Demand XAI
"""


# ── Core Packet Handler ────────────────────────────────────────────────────────

class ARPDetector:
    """
    Orchestrates the 3-tier detection pipeline for each captured ARP packet.
    """

    def __init__(self, verbose: bool = False):
        self.state_mgr  = StateManager()
        self.ml_engine  = OnlineMLEngine()
        self.verbose    = verbose

        self.stats = {
            "total":     0,
            "heuristic_alerts": 0,
            "ml_alerts":        0,
            "combined_alerts":  0,
        }

        # Start background cleanup thread (removes stale bindings every 60s)
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop, daemon=True
        )
        self._cleanup_thread.start()

    # ── Public ─────────────────────────────────────────────────────────────────

    def handle_packet(self, src_ip: str, src_mac: str,
                      dst_ip: str, op: int, ts: float) -> None:
        """
        Process a single ARP packet through all three tiers.

        Parameters
        ----------
        src_ip, src_mac, dst_ip : str
        op : int  (1 = ARP Request, 2 = ARP Reply)
        ts : float  (Unix timestamp)
        """
        self.stats["total"] += 1
        op_str = "REQUEST" if op == 1 else "REPLY  "

        if self.verbose:
            print(
                f"{Fore.CYAN}[PKT #{self.stats['total']:>5}] "
                f"ARP {op_str} | {src_ip:<15} ({src_mac}) -> {dst_ip}{Style.RESET_ALL}"
            )

        # ── Tier 1: Heuristic check ──────────────────────────────────────────
        heuristic_hit, heuristic_reason = self.state_mgr.update_and_check(
            src_ip, src_mac, dst_ip, op, ts
        )

        if heuristic_hit:
            self.stats["heuristic_alerts"] += 1
            self._print_alert(
                tier=1,
                src_ip=src_ip,
                src_mac=src_mac,
                reason=heuristic_reason,
                explanation=None,
            )

        # ── Tier 2: Online ML scoring ────────────────────────────────────────
        snapshot = self.state_mgr.get_snapshot(src_ip)
        packet_info = {"src_ip": src_ip, "src_mac": src_mac,
                       "dst_ip": dst_ip, "op": op, "ts": ts}
        features = extract(packet_info, snapshot)
        score, ml_hit = self.ml_engine.score_and_learn(features)

        if ml_hit:
            # ── Tier 3: On-Demand XAI (only generated here) ─────────────────
            explanation = self.ml_engine.explain(features)
            self.stats["ml_alerts"] += 1

            if heuristic_hit:
                self.stats["combined_alerts"] += 1

            self._print_alert(
                tier=2,
                src_ip=src_ip,
                src_mac=src_mac,
                reason=f"Anomaly score {score:.4f} ≥ threshold {self.ml_engine.threshold:.4f}",
                explanation=explanation,
            )

    def print_summary(self) -> None:
        """Print a statistics summary table."""
        s = self.stats
        bindings = self.state_mgr.current_bindings()

        print(f"\n{Fore.YELLOW}{'-'*60}")
        print(f"  IH-ARP SESSION SUMMARY")
        print(f"{'-'*60}{Style.RESET_ALL}")
        print(f"  Total ARP packets processed : {s['total']}")
        print(f"  Tier-1 heuristic alerts     : {s['heuristic_alerts']}")
        print(f"  Tier-2 ML anomaly alerts    : {s['ml_alerts']}")
        print(f"  Combined (both tiers)       : {s['combined_alerts']}")
        print(f"\n  Known IP->MAC Bindings ({len(bindings)}):")
        for ip, mac in sorted(bindings.items()):
            print(f"    {ip:<18} -> {mac}")
        print(f"{Fore.YELLOW}{'-'*60}{Style.RESET_ALL}\n")

    # ── Scapy callback ─────────────────────────────────────────────────────────

    def scapy_callback(self, pkt) -> None:
        """Scapy packet handler — extracts ARP fields and calls handle_packet."""
        if not pkt.haslayer(ARP):
            return
        arp = pkt[ARP]
        self.handle_packet(
            src_ip  = arp.psrc,
            src_mac = arp.hwsrc,
            dst_ip  = arp.pdst,
            op      = arp.op,
            ts      = time.time(),
        )

    # ── Private ────────────────────────────────────────────────────────────────

    def _print_alert(
        self,
        tier: int,
        src_ip: str,
        src_mac: str,
        reason: str,
        explanation: Optional[str],
    ) -> None:
        tier_color = Fore.YELLOW if tier == 1 else Fore.RED
        tier_label = "TIER-1 HEURISTIC" if tier == 1 else "TIER-2 ML ANOMALY"
        print(
            f"\n{tier_color}{'!'*60}\n"
            f"  [!]  ALERT - {tier_label}\n"
            f"  Source  : {src_ip} ({src_mac})\n"
            f"  Reason  : {reason}\n"
            f"{'!'*60}{Style.RESET_ALL}"
        )
        if explanation:
            print(f"{Fore.MAGENTA}{explanation}{Style.RESET_ALL}")
        print()

    def _cleanup_loop(self) -> None:
        while True:
            time.sleep(60)
            removed = self.state_mgr.cleanup_stale_entries()
            if removed:
                print(f"{Fore.BLUE}[Cleanup] Removed {removed} stale ARP binding(s).{Style.RESET_ALL}")


# ── Live Capture Mode ──────────────────────────────────────────────────────────

def run_live(iface: str, verbose: bool) -> None:
    detector = ARPDetector(verbose=verbose)

    print(f"{Fore.GREEN}[*] Listening on interface '{iface}' (BPF filter: arp){Style.RESET_ALL}")
    print(f"{Fore.GREEN}[*] Press Ctrl+C to stop.\n{Style.RESET_ALL}")

    try:
        sniff(
            iface=iface,
            filter="arp",
            prn=detector.scapy_callback,
            store=False,          # never buffer — critical for IoT low-memory
        )
    except KeyboardInterrupt:
        detector.print_summary()
    except PermissionError:
        print(
            f"\n{Fore.RED}[ERROR] Permission denied. "
            f"Run with administrator/root privileges (or install Npcap on Windows).{Style.RESET_ALL}"
        )
        sys.exit(1)
    except Exception as exc:
        print(f"\n{Fore.RED}[ERROR] {exc}{Style.RESET_ALL}")
        sys.exit(1)


# ── PCAP File Mode (For large offline datasets) ───────────────────────────────

def run_pcap(pcap_file: str, verbose: bool) -> None:
    """
    Run the detector against a pre-recorded PCAP file.
    Excellent for testing against massive academic datasets.
    """
    detector = ARPDetector(verbose=verbose)
    print(f"{Fore.GREEN}[*] Analyzing offline PCAP file: '{pcap_file}'{Style.RESET_ALL}\n")

    try:
        sniff(
            offline=pcap_file,
            filter="arp",
            prn=detector.scapy_callback,
            store=False,
        )
    except Exception as exc:
        print(f"\n{Fore.RED}[ERROR] Failed to read PCAP: {exc}{Style.RESET_ALL}")
        sys.exit(1)

    detector.print_summary()


# ── Simulation Mode ────────────────────────────────────────────────────────────

def run_sim(verbose: bool) -> None:
    """
    Run the detector against the built-in traffic simulator.
    This mode does NOT require Scapy / Npcap / root privileges.
    """
    print(f"{Fore.GREEN}[*] Running in SIMULATION mode (no live capture needed).{Style.RESET_ALL}\n")

    # Import inline so that missing scapy doesn't block sim mode
    from test_traffic import generate_traffic_scenarios

    detector = ARPDetector(verbose=verbose)
    scenarios = generate_traffic_scenarios()

    for scenario_name, packets in scenarios:
        print(f"\n{Fore.BLUE}{'='*60}")
        print(f"  SCENARIO: {scenario_name}")
        print(f"{'='*60}{Style.RESET_ALL}")
        for pkt in packets:
            detector.handle_packet(**pkt)
            time.sleep(0.01)   # simulate ~100pps wire speed

    detector.print_summary()


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IH-ARP: Intelligent Hybrid ARP Spoofing Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --sim                    # offline demo, no root needed\n"
            "  python main.py --iface Wi-Fi            # live capture on Windows\n"
            "  sudo python main.py --iface eth0        # live capture on Linux\n"
            "  python main.py --iface eth0 --verbose   # verbose packet logging\n"
        ),
    )
    p.add_argument(
        "--iface", "-i",
        default="eth0",
        help="Network interface to listen on (default: eth0)",
    )
    p.add_argument(
        "--sim", "-s",
        action="store_true",
        help="Run in simulation mode (no live capture / Npcap required)",
    )
    p.add_argument(
        "--pcap", "-p",
        help="Path to an offline PCAP file to analyze (e.g., massive_attack.pcap)",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print every ARP packet processed (slower but informative)",
    )
    return p


def main() -> None:
    print(Fore.CYAN + BANNER + Style.RESET_ALL)
    args = build_parser().parse_args()

    if args.sim:
        run_sim(verbose=args.verbose)
    elif args.pcap:
        if not SCAPY_AVAILABLE:
            print(f"{Fore.RED}[ERROR] Scapy is required to read PCAP files.{Style.RESET_ALL}")
            sys.exit(1)
        run_pcap(pcap_file=args.pcap, verbose=args.verbose)
    else:
        if not SCAPY_AVAILABLE:
            print(
                f"{Fore.RED}[ERROR] Scapy is not installed. "
                f"Install it with: pip install scapy\n"
                f"Or run in simulation mode: python main.py --sim{Style.RESET_ALL}"
            )
            sys.exit(1)
        run_live(iface=args.iface, verbose=args.verbose)


if __name__ == "__main__":
    main()
