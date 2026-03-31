"""
Medical Triage Environment — Core Logic
Real-world task: AI agent triages patients to correct department,
assigns urgency, and recommends treatment steps.

Tasks:
  easy   → Symptom-to-department classification
  medium → Urgency level assignment (1-5)
  hard   → Full triage with treatment recommendation
"""
import uuid
import random
from typing import Optional
from models import TriageAction, TriageObservation, TriageReward

# ── PATIENT CASES DATABASE ───────────────────────────────────────────────────
CASES = [
    {
        "patient_id": "P001",
        "symptoms": ["chest pain", "shortness of breath", "sweating"],
        "age": 58, "gender": "male",
        "medical_history": ["hypertension", "diabetes"],
        "correct_department": "cardiology",
        "correct_urgency": 5,
        "correct_steps": ["ECG", "cardiac enzymes", "oxygen therapy", "aspirin"],
    },
    {
        "patient_id": "P002",
        "symptoms": ["mild fever", "sore throat", "runny nose"],
        "age": 25, "gender": "female",
        "medical_history": [],
        "correct_department": "general",
        "correct_urgency": 1,
        "correct_steps": ["rest", "fluids", "paracetamol"],
    },
    {
        "patient_id": "P003",
        "symptoms": ["severe headache", "stiff neck", "sensitivity to light", "fever"],
        "age": 19, "gender": "male",
        "medical_history": [],
        "correct_department": "emergency",
        "correct_urgency": 5,
        "correct_steps": ["lumbar puncture", "IV antibiotics", "CT scan", "isolation"],
    },
    {
        "patient_id": "P004",
        "symptoms": ["abdominal pain", "nausea", "vomiting", "loss of appetite"],
        "age": 34, "gender": "female",
        "medical_history": ["appendicitis history"],
        "correct_department": "surgery",
        "correct_urgency": 4,
        "correct_steps": ["ultrasound", "CBC test", "IV fluids", "surgical consult"],
    },
    {
        "patient_id": "P005",
        "symptoms": ["blurred vision", "increased thirst", "frequent urination", "fatigue"],
        "age": 45, "gender": "male",
        "medical_history": ["family history of diabetes"],
        "correct_department": "endocrinology",
        "correct_urgency": 3,
        "correct_steps": ["blood glucose test", "HbA1c", "dietitian referral", "metformin"],
    },
    {
        "patient_id": "P006",
        "symptoms": ["sudden weakness on one side", "slurred speech", "facial drooping"],
        "age": 67, "gender": "female",
        "medical_history": ["hypertension", "atrial fibrillation"],
        "correct_department": "emergency",
        "correct_urgency": 5,
        "correct_steps": ["CT brain", "thrombolysis assessment", "NIH stroke scale", "neurology consult"],
    },
    {
        "patient_id": "P007",
        "symptoms": ["rash", "itching", "swollen lips", "hives"],
        "age": 22, "gender": "female",
        "medical_history": ["penicillin allergy"],
        "correct_department": "emergency",
        "correct_urgency": 4,
        "correct_steps": ["epinephrine", "antihistamines", "corticosteroids", "observation"],
    },
    {
        "patient_id": "P008",
        "symptoms": ["persistent cough", "weight loss", "night sweats", "blood in sputum"],
        "age": 52, "gender": "male",
        "medical_history": ["smoker"],
        "correct_department": "pulmonology",
        "correct_urgency": 3,
        "correct_steps": ["chest X-ray", "sputum culture", "TB test", "bronchoscopy"],
    },
]

TASKS = {
    "easy": {
        "id": "easy",
        "description": (
            "EASY TASK: Based on the patient's symptoms, "
            "classify them into the correct department. "
            "Focus only on choosing the right department. "
            "Set urgency to 1 and steps to [] if unsure."
        ),
    },
    "medium": {
        "id": "medium",
        "description": (
            "MEDIUM TASK: Assign the correct urgency level (1-5) "
            "AND the correct department for this patient. "
            "1=low urgency, 5=critical/life-threatening. "
            "Set steps to [] if unsure."
        ),
    },
    "hard": {
        "id": "hard",
        "description": (
            "HARD TASK: Perform a COMPLETE triage — assign the correct department, "
            "urgency level (1-5), AND provide at least 3 correct treatment/diagnostic steps. "
            "All three dimensions will be scored."
        ),
    },
}


# ── GRADER ───────────────────────────────────────────────────────────────────
def grade(action: TriageAction, case: dict, task_id: str) -> TriageReward:
    dept_score = 0.0
    urgency_score = 0.0
    treatment_score = 0.0

    # Department scoring (easy, medium, hard)
    if action.department.lower().strip() == case["correct_department"].lower():
        dept_score = 0.4
    elif action.department.lower() in ["emergency"] and case["correct_urgency"] >= 4:
        dept_score = 0.2  # partial credit for sending critical to emergency

    # Urgency scoring (medium, hard only)
    if task_id in ["medium", "hard"]:
        diff = abs(action.urgency_level - case["correct_urgency"])
        if diff == 0:
            urgency_score = 0.3
        elif diff == 1:
            urgency_score = 0.2
        elif diff == 2:
            urgency_score = 0.1

    # Treatment scoring (hard only)
    if task_id == "hard":
        correct_set = set(s.lower() for s in case["correct_steps"])
        agent_set = set(s.lower().strip() for s in action.recommended_steps)
        matches = len(correct_set & agent_set)
        treatment_score = min(0.3, matches * 0.1)

    total = round(dept_score + urgency_score + treatment_score, 3)

    if total >= 0.9:
        feedback = "Excellent triage! All dimensions correct."
    elif total >= 0.6:
        feedback = f"Good triage. Dept: {dept_score:.1f}/0.4, Urgency: {urgency_score:.1f}/0.3, Treatment: {treatment_score:.1f}/0.3"
    elif total >= 0.3:
        feedback = f"Partial credit. Review urgency and department assignment."
    else:
        feedback = f"Incorrect triage. Expected dept={case['correct_department']}, urgency={case['correct_urgency']}."

    return TriageReward(
        department_score=dept_score,
        urgency_score=urgency_score,
        treatment_score=treatment_score,
        total=total,
        feedback=feedback,
    )


# ── ENVIRONMENT ──────────────────────────────────────────────────────────────
class MedicalTriageEnvironment:
    def __init__(self):
        self._episode_id = str(uuid.uuid4())
        self._step_count = 0
        self._current_case = None
        self._current_task = None
        self._cumulative_score = 0.0
        self._done = False
        self._max_steps = 1  # Each case = 1 step (one triage decision)

    def reset(self, task_id: str = "easy", seed: Optional[int] = None) -> TriageObservation:
        """Initialize a new episode."""
        if seed is not None:
            random.seed(seed)

        self._episode_id = str(uuid.uuid4())
        self._step_count = 0
        self._cumulative_score = 0.0
        self._done = False
        self._current_task = TASKS.get(task_id, TASKS["easy"])
        self._current_case = random.choice(CASES)

        return TriageObservation(
            patient_id=self._current_case["patient_id"],
            symptoms=self._current_case["symptoms"],
            age=self._current_case["age"],
            gender=self._current_case["gender"],
            medical_history=self._current_case["medical_history"],
            task_id=self._current_task["id"],
            task_description=self._current_task["description"],
            score=0.0,
            done=False,
            feedback="New patient admitted. Please triage.",
            reward=0.0,
        )

    def step(self, action: TriageAction) -> TriageObservation:
        """Execute one triage decision."""
        if self._done:
            return self._make_obs(0.0, "Episode already done. Call reset().", done=True)

        self._step_count += 1
        reward_obj = grade(action, self._current_case, self._current_task["id"])
        self._cumulative_score = reward_obj.total
        self._done = True  # One triage per episode

        return TriageObservation(
            patient_id=self._current_case["patient_id"],
            symptoms=self._current_case["symptoms"],
            age=self._current_case["age"],
            gender=self._current_case["gender"],
            medical_history=self._current_case["medical_history"],
            task_id=self._current_task["id"],
            task_description=self._current_task["description"],
            score=self._cumulative_score,
            done=True,
            feedback=reward_obj.feedback,
            reward=reward_obj.total,
        )

    def state(self) -> dict:
        """Return current episode metadata."""
        return {
            "episode_id": self._episode_id,
            "step_count": self._step_count,
            "current_task": self._current_task["id"] if self._current_task else None,
            "cumulative_score": self._cumulative_score,
            "done": self._done,
        }

    def _make_obs(self, reward: float, feedback: str, done: bool) -> TriageObservation:
        return TriageObservation(
            patient_id=self._current_case["patient_id"] if self._current_case else "N/A",
            symptoms=self._current_case["symptoms"] if self._current_case else [],
            age=self._current_case["age"] if self._current_case else 0,
            gender=self._current_case["gender"] if self._current_case else "unknown",
            medical_history=self._current_case["medical_history"] if self._current_case else [],
            task_id=self._current_task["id"] if self._current_task else "easy",
            task_description="",
            score=self._cumulative_score,
            done=done,
            feedback=feedback,
            reward=reward,
        )
