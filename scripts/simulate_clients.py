"""
Simulation script to launch multiple FL clients that generate synthetic traffic 
and occasionally inject anomalies to trigger the neutralization engine.
"""

import argparse
import multiprocessing
import time
import random
import logging
import requests

from fedguard.federation.client import start_client
from fedguard.datasets.loaders import SyntheticIoTDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_client(client_id: str, server_address: str, dp_sigma: float):
    """Run a single Flower client."""
    # We delay startup slightly to avoid all clients hitting server at exact same ms
    time.sleep(random.uniform(0.5, 2.0))
    try:
        start_client(server_address=server_address, client_id=client_id, dp_sigma=dp_sigma)
    except Exception as e:
        logger.error(f"Client {client_id} failed: {e}")


def inject_anomalies(dashboard_url: str):
    """Background process that periodically injects an anomaly."""
    generator = SyntheticIoTDataset()
    
    # Wait for federation to start
    time.sleep(10)
    
    while True:
        time.sleep(random.randint(15, 30))
        
        device_id = f"device-{random.randint(1, 3)}"
        logger.info(f"\n--- INJECTING ANOMALY FOR {device_id} ---")
        
        # Generate some attack traffic
        attack_data = generator.generate_attack_traffic("ddos", num_samples=1)
        
        # In a real setup, the client would detect this. For the simulation dashboard,
        # we'll just push a mock anomaly directly so it shows up on the UI.
        try:
            score = random.uniform(0.75, 0.95)
            anomaly_payload = {
                "device_id": device_id,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "score": score,
                "is_anomaly": True,
                "features": attack_data[0].tolist()
            }
            requests.post(f"{dashboard_url}/internal/push_anomaly", json=anomaly_payload)
            
            # Also simulate the rule generation
            rule_payload = {
                "rule_id": f"rule-{random.randint(1000, 9999)}",
                "device_id": device_id,
                "action": "BLOCK" if score > 0.9 else "RATE_LIMIT",
                "iptables_command": f"iptables -A INPUT -s 192.168.1.{random.randint(100, 110)} -j DROP",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            }
            requests.post(f"{dashboard_url}/internal/push_rule", json=rule_payload)
            
        except Exception as e:
            logger.warning(f"Could not push anomaly to dashboard: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--server", type=str, default="127.0.0.1:8081")
    parser.add_argument("--dashboard", type=str, default="http://127.0.0.1:8080")
    args = parser.parse_args()

    processes = []

    # Start anomaly injector
    p_injector = multiprocessing.Process(target=inject_anomalies, args=(args.dashboard,))
    p_injector.start()
    processes.append(p_injector)

    # Start FL clients
    for i in range(args.num_clients):
        p = multiprocessing.Process(
            target=run_client, 
            args=(f"client-{i+1}", args.server, 0.01)
        )
        p.start()
        processes.append(p)

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        logger.info("Shutting down simulation...")
        for p in processes:
            p.terminate()
