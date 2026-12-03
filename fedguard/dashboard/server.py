"""
FastAPI server for the FedGuard-IoT real-time dashboard.
Provides REST endpoints and WebSockets for live threat monitoring.
"""

import asyncio
import json
import logging
from collections import deque
from pathlib import Path
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="FedGuard-IoT Dashboard")

logger = logging.getLogger(__name__)

# In-memory state for the dashboard
MAX_HISTORY = 100
GLOBAL_STATE = {
    "federation": {
        "round": 0,
        "active_clients": 0,
        "global_loss": 0.0,
    },
    "anomalies": deque(maxlen=MAX_HISTORY),
    "rules": deque(maxlen=MAX_HISTORY)
}

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("New WebSocket connection")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.error(f"Error sending WebSocket message: {e}")

manager = ConnectionManager()


# Mount static files (ensure the directory exists)
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serve the main dashboard HTML."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>Dashboard UI not found</h1><p>Ensure static/index.html exists.</p>"


@app.get("/api/status")
async def get_status():
    """Get current federation status."""
    return GLOBAL_STATE["federation"]


@app.get("/api/anomalies")
async def get_anomalies():
    """Get recent anomalies."""
    return list(GLOBAL_STATE["anomalies"])


@app.get("/api/rules")
async def get_rules():
    """Get active firewall rules."""
    return list(GLOBAL_STATE["rules"])


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time dashboard updates."""
    await manager.connect(websocket)
    try:
        # Send initial state
        await websocket.send_json({
            "type": "init",
            "federation": GLOBAL_STATE["federation"],
            "anomalies": list(GLOBAL_STATE["anomalies"]),
            "rules": list(GLOBAL_STATE["rules"])
        })
        while True:
            # Keep connection alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# -------------------------------------------------------------------------
# Internal API (used by the FL server/clients to push data to the dashboard)
# -------------------------------------------------------------------------

@app.post("/internal/update_federation")
async def update_federation(data: dict):
    GLOBAL_STATE["federation"].update(data)
    await manager.broadcast({
        "type": "federation_update",
        "data": GLOBAL_STATE["federation"]
    })
    return {"status": "ok"}


@app.post("/internal/push_anomaly")
async def push_anomaly(data: dict):
    GLOBAL_STATE["anomalies"].appendleft(data)
    await manager.broadcast({
        "type": "new_anomaly",
        "data": data
    })
    return {"status": "ok"}


@app.post("/internal/push_rule")
async def push_rule(data: dict):
    GLOBAL_STATE["rules"].appendleft(data)
    await manager.broadcast({
        "type": "new_rule",
        "data": data
    })
    return {"status": "ok"}
