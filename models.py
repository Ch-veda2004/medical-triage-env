"""
Medical Triage Environment — Typed Models
Action, Observation, Reward (Pydantic)
"""
from typing import Optional, List
from pydantic import BaseModel


# ── ACTION ──────────────────────────────────────────────────────────────────
class TriageAction(BaseModel):
    """Action taken by the agent."""
    department: str        # e.g. "cardiology", "emergency", "general"
    urgency_level: int     # 1 (low) to 5 (critical)
    recommended_steps: List[str]  # list of recommended treatment steps


# ── OBSERVATION ─────────────────────────────────────────────────────────────
class TriageObservation(BaseModel):
    """Observation returned to the agent after reset() or step()."""
    patient_id: str
    symptoms: List[str]
    age: int
    gender: str
    medical_history: List[str]
    task_id: str           # which task: easy / medium / hard
    task_description: str
    score: float           # current cumulative score 0.0–1.0
    done: bool
    feedback: str          # human-readable feedback on last action
    reward: float          # reward for last step


# ── REWARD ───────────────────────────────────────────────────────────────────
class TriageReward(BaseModel):
    """Reward breakdown."""
    department_score: float    # 0.0–0.4
    urgency_score: float       # 0.0–0.3
    treatment_score: float     # 0.0–0.3
    total: float               # 0.0–1.0
    feedback: str
