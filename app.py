"""
Medical Triage Environment — FastAPI Server
Exposes reset(), step(), state() over HTTP + WebSocket
Compatible with OpenEnv spec
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import json

from models import TriageAction, TriageObservation
from server.medical_triage_environment import MedicalTriageEnvironment

app = FastAPI(
    title="Medical Triage Environment",
    description="OpenEnv-compatible real-world medical triage environment.",
    version="1.0.0",
)

# Global environment instance
env = MedicalTriageEnvironment()


@app.get("/")
def root():
    return {"status": "ok", "env": "medical-triage-env", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(task_id: str = "easy", seed: int = None):
    """Reset the environment and return initial observation."""
    obs = env.reset(task_id=task_id, seed=seed)
    return obs.model_dump()


@app.post("/step")
def step(action: TriageAction):
    """Execute one step and return observation + reward."""
    obs = env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": obs.reward,
        "done": obs.done,
        "info": {"feedback": obs.feedback, "score": obs.score},
    }


@app.get("/state")
def state():
    """Return current episode metadata."""
    return env.state()


@app.get("/tasks")
def list_tasks():
    """List all available tasks."""
    return {
        "tasks": [
            {"id": "easy",   "description": "Symptom-to-department classification"},
            {"id": "medium", "description": "Department + urgency level assignment"},
            {"id": "hard",   "description": "Full triage: department + urgency + treatment steps"},
        ]
    }


# ── WebSocket endpoint (OpenEnv spec) ────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            method = payload.get("method")

            if method == "reset":
                task_id = payload.get("task_id", "easy")
                seed = payload.get("seed", None)
                obs = env.reset(task_id=task_id, seed=seed)
                await websocket.send_text(json.dumps(obs.model_dump()))

            elif method == "step":
                action_data = payload.get("action", {})
                action = TriageAction(**action_data)
                obs = env.step(action)
                result = {
                    "observation": obs.model_dump(),
                    "reward": obs.reward,
                    "done": obs.done,
                    "info": {"feedback": obs.feedback},
                }
                await websocket.send_text(json.dumps(result))

            elif method == "state":
                await websocket.send_text(json.dumps(env.state()))

            else:
                await websocket.send_text(json.dumps({"error": f"Unknown method: {method}"}))

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
