"""
Autonomous Neutralization Engine for IoT threats.
Generates and executes firewall rules (iptables/nftables) or 
device quarantines based on anomaly scores.
"""

import logging
import os
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List

from ..detection.autoencoder import AnomalyResult

logger = logging.getLogger(__name__)


@dataclass
class FirewallRule:
    """Represents a generated mitigation rule."""
    rule_id: str
    device_id: str
    action: str          # "BLOCK", "RATE_LIMIT", "QUARANTINE"
    iptables_command: str
    nftables_command: str
    created_at: str
    expires_at: str

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "device_id": self.device_id,
            "action": self.action,
            "iptables_command": self.iptables_command,
            "nftables_command": self.nftables_command,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }


class NeutralizationEngine:
    """
    Evaluates anomalies and enforces autonomous neutralization policies.
    """
    def __init__(self):
        self.active_rules: Dict[str, FirewallRule] = {}
        # In a real system, device_id would map to a MAC or IP address.
        # Here we mock the mapping for demonstration.
        self.device_registry = {
            "device-1": {"ip": "192.168.1.101", "mac": "00:1A:2B:3C:4D:5E"},
            "device-2": {"ip": "192.168.1.102", "mac": "00:1A:2B:3C:4D:5F"},
            "device-3": {"ip": "192.168.1.103", "mac": "00:1A:2B:3C:4D:60"},
        }

    def generate_rule(self, anomaly: AnomalyResult) -> FirewallRule:
        """
        Determine the appropriate action based on severity and generate the rule.
        """
        rule_id = f"rule-{str(uuid.uuid4())[:8]}"
        now = datetime.utcnow()
        
        # Policy thresholds
        if anomaly.score > 0.9:
            action = "BLOCK"
            ttl_minutes = 60
        elif anomaly.score > 0.7:
            action = "RATE_LIMIT"
            ttl_minutes = 30
        elif anomaly.score > 0.5:
            action = "QUARANTINE"
            ttl_minutes = 15
        else:
            action = "LOG_ONLY"
            ttl_minutes = 0

        # Look up device IP/MAC
        dev_info = self.device_registry.get(anomaly.device_id, {"ip": "10.0.0.99", "mac": "00:00:00:00:00:00"})
        ip = dev_info["ip"]
        mac = dev_info["mac"]

        # Generate commands
        iptables_cmd = ""
        nftables_cmd = ""
        
        if action == "BLOCK":
            iptables_cmd = f"sudo iptables -A INPUT -s {ip} -j DROP"
            nftables_cmd = f"nft add rule ip filter input ip saddr {ip} drop"
        elif action == "RATE_LIMIT":
            iptables_cmd = f"sudo iptables -A INPUT -s {ip} -m limit --limit 10/min -j ACCEPT\nsudo iptables -A INPUT -s {ip} -j DROP"
            nftables_cmd = f"nft add rule ip filter input ip saddr {ip} limit rate 10/minute accept\nnft add rule ip filter input ip saddr {ip} drop"
        elif action == "QUARANTINE":
            # Route to an isolated VLAN or honeypot (mock command)
            iptables_cmd = f"sudo iptables -t nat -A PREROUTING -s {ip} -j DNAT --to-destination 192.168.99.1"
            nftables_cmd = f"nft add rule ip nat prerouting ip saddr {ip} dnat to 192.168.99.1"

        rule = FirewallRule(
            rule_id=rule_id,
            device_id=anomaly.device_id,
            action=action,
            iptables_command=iptables_cmd,
            nftables_command=nftables_cmd,
            created_at=now.isoformat(),
            expires_at=(now + timedelta(minutes=ttl_minutes)).isoformat()
        )
        
        if action != "LOG_ONLY":
            self.active_rules[rule_id] = rule
            
        return rule

    def execute_rule(self, rule: FirewallRule, dry_run: bool = True) -> bool:
        """
        Execute the mitigation command on the local system.
        """
        if rule.action == "LOG_ONLY" or not rule.iptables_command:
            return True
            
        if dry_run:
            logger.info(f"[DRY RUN] Would execute: {rule.iptables_command}")
            return True
            
        try:
            logger.warning(f"EXECUTING MITIGATION: {rule.iptables_command}")
            # DANGEROUS: Executes root system commands. 
            # In a real environment, this should go through a privilege separation layer.
            for cmd in rule.iptables_command.split('\n'):
                subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to execute rule: {e.stderr.decode('utf-8')}")
            return False

    def list_active_rules(self) -> List[dict]:
        """Return rules that haven't expired."""
        now = datetime.utcnow().isoformat()
        valid_rules = []
        expired_keys = []
        
        for k, r in self.active_rules.items():
            if r.expires_at > now:
                valid_rules.append(r.to_dict())
            else:
                expired_keys.append(k)
                
        # Clean up expired
        for k in expired_keys:
            # In a real system, we would also run `iptables -D` to remove the rule
            logger.info(f"Rule {k} expired. Removing from tracking.")
            del self.active_rules[k]
            
        return valid_rules
