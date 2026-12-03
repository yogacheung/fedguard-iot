# FedGuard-IoT 🛡️🌐

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

Federated learning IoT intrusion detection system (IDS) with autonomous threat neutralization.

## Architecture

```text
      [ IoT Device ]     [ IoT Device ]     [ IoT Device ]
            │                  │                  │
    ┌───────▼──────┐   ┌───────▼──────┐   ┌───────▼──────┐
    │  FL Client 1 │   │  FL Client 2 │   │  FL Client 3 │
    │ (Autoencoder)│   │ (Autoencoder)│   │ (Autoencoder)│
    └───────┬──────┘   └───────┬──────┘   └───────┬──────┘
            │                  │                  │
            │      [ DP Noised Gradients ]        │
            └──────────────┐   │  ┌───────────────┘
                           ▼   ▼  ▼
                     ┌──────────────────┐
                     │    FL Server     │ (Federated Averaging)
                     └──────────────────┘
                               │
                ┌──────────────▼──────────────┐
                │   Neutralization Engine     │
                │ (Auto Firewall Rule Gen)    │
                └──────────────┬──────────────┘
                               │
                     ┌─────────▼─────────┐
                     │ LLM Explainer     │ (MITRE ATT&CK Mapping)
                     └─────────┬─────────┘
                               ▼
                       [ Real-time Dashboard ]
```

## Quick Start

### Simulation with Docker Compose

Run the full stack (FL Server, Dashboard, and 2 FL Clients) locally:

```bash
cp .env.example .env
docker compose up --build
```
Navigate to `http://localhost:8080` to view the real-time dashboard.

### Local Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Start the dashboard:
```bash
uvicorn fedguard.dashboard.server:app --host 0.0.0.0 --port 8080
```

Start the FL Server:
```bash
python -c "from fedguard.federation.server import start_server; start_server()"
```

Start the multi-client simulation script:
```bash
python scripts/simulate_clients.py --num-clients 3
```

## Neutralization Actions

The `NeutralizationEngine` automatically generates mitigating firewall rules based on the autoencoder anomaly score:

| Score Threshold | Action | Description | `iptables` Equivalent |
|---|---|---|---|
| `> 0.9` | **BLOCK** | Immediate traffic drop | `iptables -A INPUT -s <IP> -j DROP` |
| `> 0.7` | **RATE_LIMIT** | Throttle traffic to 10/min | `iptables -A INPUT -m limit --limit 10/min...` |
| `> 0.5` | **QUARANTINE** | DNAT to isolated honeypot | `iptables -t nat -A PREROUTING ... -j DNAT` |
| `< 0.5` | **LOG_ONLY** | Normal operation | N/A |

*Note: By default, the engine runs in `DRY_RUN=true` mode and only logs the commands. Set `DRY_RUN=false` and run as root to actively enforce rules on the host.*

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | Key for LLM-based MITRE ATT&CK reports | "" |
| `ANTHROPIC_API_KEY` | Fallback key for Anthropic Claude | "" |
| `ANOMALY_THRESHOLD` | Autoencoder MSE threshold | `0.05` |
| `DRY_RUN` | If false, executes root `iptables` commands | `true` |
| `FL_ROUNDS` | Number of Federated Learning rounds | `10` |
| `FL_MIN_CLIENTS` | Minimum clients required to start round | `2` |
