"""
Policy-Driven Autonomous Neutralization Engine with Allowlists & TTL Rollback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class MitigationRecord:
    target_ip: str
    action: str  # ALERT | RATE_LIMIT | ISOLATE_VLAN | BLOCK_IP
    reason: str
    created_at: float
    expires_at: float
    active: bool = True


class NeutralizationPolicyEngine:
    """Graduated response engine that protects critical ICS assets via allowlists and TTL expiry."""

    def __init__(self, critical_allowlist: Optional[Set[str]] = None, default_ttl_seconds: float = 600.0):
        self.critical_allowlist: Set[str] = set(critical_allowlist or {"127.0.0.1"})
        self.default_ttl_seconds = default_ttl_seconds
        self.active_mitigations: Dict[str, MitigationRecord] = {}
        self.audit_history: List[Dict[str, object]] = []

    def decide_action(self, target_ip: str, anomaly_score: float, threshold: float) -> str:
        if target_ip in self.critical_allowlist:
            return "ALERT"
        ratio = anomaly_score / max(threshold, 1e-6)
        if ratio >= 3.0:
            return "BLOCK_IP"
        if ratio >= 2.0:
            return "ISOLATE_VLAN"
        if ratio >= 1.2:
            return "RATE_LIMIT"
        return "ALERT"

    def apply(
        self,
        target_ip: str,
        anomaly_score: float,
        threshold: float,
        reason: str = "Anomalous IoT traffic",
        now: Optional[float] = None,
    ) -> MitigationRecord:
        ts = now if now is not None else time.time()
        action = self.decide_action(target_ip, anomaly_score, threshold)
        rec = MitigationRecord(
            target_ip=target_ip,
            action=action,
            reason=reason,
            created_at=ts,
            expires_at=ts + self.default_ttl_seconds,
            active=True,
        )
        if action != "ALERT":
            self.active_mitigations[target_ip] = rec
        self.audit_history.append(
            {
                "timestamp": ts,
                "target_ip": target_ip,
                "action": action,
                "reason": reason,
                "allowlisted": target_ip in self.critical_allowlist,
            }
        )
        return rec

    def expire_stale(self, now: Optional[float] = None) -> List[str]:
        ts = now if now is not None else time.time()
        expired: List[str] = []
        for ip, rec in list(self.active_mitigations.items()):
            if ts >= rec.expires_at:
                rec.active = False
                del self.active_mitigations[ip]
                expired.append(ip)
        return expired
