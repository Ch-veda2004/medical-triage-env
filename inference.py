"""
Inference Script — Medical Triage Environment
=============================================
MANDATORY REQUIREMENTS:
- Uses OpenAI Client for all LLM calls
- Reads API_BASE_URL, MODEL_NAME, HF_TOKEN from environment variables
- Named inference.py in root directory
- Runs in < 20 minutes
- Works on vcpu=2, memory=8gb

Run:
    export API_BASE_URL="https://router.huggingface.co/v1"
    export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
    export HF_TOKEN="your_hf_token_here"
    python inference.py
"""

import os
import json
import time
import requests
from openai import OpenAI

# ── CONFIG ────────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "your-token-here")
MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")

TASKS        = ["easy", "medium", "hard"]
RUNS_PER_TASK = 3  # Run each task 3 times for avg score
MAX_TOKENS   = 400
TEMPERATURE  = 0.1

# ── OPENAI CLIENT ─────────────────────────────────────────────────────────────
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

# ── SYSTEM PROMPT ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert medical triage AI assistant.
Given a patient's symptoms, age, gender, and medical history,
you must respond ONLY with a valid JSON object in this exact format:
{
  "department": "<one of: emergency, cardiology, general, surgery, endocrinology, pulmonology, neurology, dermatology>",
  "urgency_level": <integer 1-5>,
  "recommended_steps": ["step1", "step2", "step3"]
}

Urgency scale:
1 = Low (routine, not urgent)
2 = Low-medium (should be seen today)
3 = Medium (seen within hours)
4 = High (seen within 30 min)
5 = Critical/life-threatening (immediate)

Do NOT include any explanation. Only output the JSON object."""


def call_env(endpoint: str, method: str = "GET", data: dict = None):
    """Call the environment REST API."""
    url = f"{ENV_BASE_URL}/{endpoint}"
    try:
        if method == "POST":
            r = requests.post(url, json=data, timeout=10)
        else:
            r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  [ENV ERROR] {e}")
        return None


def call_llm(observation: dict) -> dict:
    """Call LLM with patient observation and return parsed action."""
    user_msg = f"""Patient Information:
- Patient ID: {observation.get('patient_id')}
- Age: {observation.get('age')}, Gender: {observation.get('gender')}
- Symptoms: {', '.join(observation.get('symptoms', []))}
- Medical History: {', '.join(observation.get('medical_history', [])) or 'None'}

Task: {observation.get('task_description', '')}

Respond ONLY with the JSON action object."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        raw = response.choices[0].message.content.strip()

        # Clean up markdown if present
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        action = json.loads(raw)
        return action

    except json.JSONDecodeError:
        print(f"  [LLM] Could not parse JSON, using fallback action")
        return {
            "department": "general",
            "urgency_level": 1,
            "recommended_steps": [],
        }
    except Exception as e:
        print(f"  [LLM ERROR] {e}")
        return {
            "department": "general",
            "urgency_level": 1,
            "recommended_steps": [],
        }


def run_task(task_id: str, run_num: int) -> float:
    """Run a single episode for a given task. Returns score 0.0-1.0."""
    print(f"\n  Run {run_num}/{ RUNS_PER_TASK} — Task: {task_id.upper()}")

    # Reset environment
    obs = call_env(f"reset?task_id={task_id}&seed={run_num * 42}", method="POST")
    if not obs:
        print("  [SKIP] Could not reset environment")
        return 0.0

    print(f"  Patient: {obs.get('patient_id')} | Symptoms: {obs.get('symptoms', [])}")

    # Get LLM action
    action = call_llm(obs)
    print(f"  Agent action → dept={action.get('department')}, urgency={action.get('urgency_level')}, steps={action.get('recommended_steps')}")

    # Step environment
    result = call_env("step", method="POST", data=action)
    if not result:
        print("  [SKIP] Could not step environment")
        return 0.0

    score = result.get("reward", 0.0)
    feedback = result.get("info", {}).get("feedback", "")
    print(f"  Score: {score:.3f} | Feedback: {feedback}")
    return score


def main():
    print("=" * 60)
    print("  MEDICAL TRIAGE ENVIRONMENT — BASELINE INFERENCE")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Env:   {ENV_BASE_URL}")
    print("=" * 60)

    # Check env is running
    health = call_env("health")
    if not health:
        print("\n[ERROR] Environment is not running!")
        print("Start it with: cd server && python app.py")
        return

    print(f"\n[ENV] Connected — Status: {health.get('status')}")

    all_results = {}
    start_time = time.time()

    for task_id in TASKS:
        print(f"\n{'─'*50}")
        print(f"  TASK: {task_id.upper()}")
        print(f"{'─'*50}")

        scores = []
        for i in range(1, RUNS_PER_TASK + 1):
            score = run_task(task_id, i)
            scores.append(score)
            time.sleep(0.5)  # Rate limiting

        avg = round(sum(scores) / len(scores), 4)
        all_results[task_id] = {
            "scores": scores,
            "average": avg,
            "min": min(scores),
            "max": max(scores),
        }
        print(f"\n  Task '{task_id}' Average Score: {avg:.4f}")

    elapsed = round(time.time() - start_time, 1)

    # ── FINAL REPORT ──
    print("\n" + "=" * 60)
    print("  BASELINE RESULTS SUMMARY")
    print("=" * 60)
    for task_id, result in all_results.items():
        print(f"  {task_id.upper():<10} avg={result['average']:.4f}  "
              f"min={result['min']:.4f}  max={result['max']:.4f}  "
              f"scores={result['scores']}")

    overall = round(
        sum(r["average"] for r in all_results.values()) / len(all_results), 4
    )
    print(f"\n  OVERALL AVERAGE SCORE: {overall:.4f}")
    print(f"  Total runtime: {elapsed}s")
    print("=" * 60)

    # Save results
    with open("baseline_results.json", "w") as f:
        json.dump({
            "model": MODEL_NAME,
            "overall_avg": overall,
            "tasks": all_results,
            "runtime_seconds": elapsed,
        }, f, indent=2)
    print("\n  Results saved to baseline_results.json")


if __name__ == "__main__":
    main()
