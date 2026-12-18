"""Offline checks for the practice set, plus an optional live GPT-OSS run.

`python -m robotutor benchmark` does not load the 20B model. Live ablations
require `--live` because each answer can take minutes and several gigabytes.
Reference answers in this directory are not part of the document index.
Numerical checks compare the deterministic engine with handwritten targets.
Open-ended formulation questions are left for manual grading; this script does
not invent a score for them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from robotutor.formulation import ProblemState, apply_user_text
from robotutor.math.registry import execute

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions.jsonl"
MULTITURN = ROOT / "multiturn.jsonl"

ABLATIONS = {
    "A": {"retrieval_enabled": False, "tools_enabled": False, "retrieval_mode": "keyword", "categories": None},
    "B": {"retrieval_enabled": True, "tools_enabled": False, "retrieval_mode": "keyword", "categories": None},
    "C": {"retrieval_enabled": True, "tools_enabled": False, "retrieval_mode": "hybrid", "categories": None},
    "D": {"retrieval_enabled": True, "tools_enabled": False, "retrieval_mode": "keyword", "categories": ["templates"]},
    "E": {"retrieval_enabled": False, "tools_enabled": True, "retrieval_mode": "keyword", "categories": None},
    "F": {"retrieval_enabled": True, "tools_enabled": True, "retrieval_mode": "keyword", "categories": None},
}


def load_questions() -> list[dict]:
    rows = []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _close(actual, expected, tolerance=1e-6) -> bool:
    if isinstance(expected, float):
        return abs(float(actual) - expected) <= tolerance
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(_close(left, right, tolerance) for left, right in zip(actual, expected))
    return actual == expected


def handwritten_targets() -> dict[str, object]:
    wrapped = (-6.2 + math.pi) % (2.0 * math.pi) - math.pi
    return {
        "bayes-normalize": [0.1 / 0.3, 0.2 / 0.3],
        "covariance-build": [[4.0, 3.0], [3.0, 9.0]],
        "kf-predict": [[1.25]],
        "bearing-jacobian": [[0.0, -1.0, 0.0, 1.0]],
        "range-bearing-jacobian": [[-1.0, 0.0, 0.0, 1.0, 0.0], [0.0, -1.0, -1.0, 0.0, 1.0]],
        "cross-covariance-gain": [[0.5], [0.25]],
        "joseph": [[0.5]],
        "angle-wrap": [wrapped],
        "particle-ess": 1.0 / (0.2**2 + 0.2**2 + 0.6**2),
        "mdp-value": [8.0 / 3.0, 0.0],
        "policy-greedy": [1],
        "occupancy": 0.8,
    }


def check_questions() -> list[str]:
    errors = []
    questions = load_questions()
    ids = [item["id"] for item in questions]
    if len(ids) != len(set(ids)):
        errors.append("duplicate question ids")
    if len(questions) < 20:
        errors.append("expected at least 20 practice questions")
    required = {"id", "topic", "difficulty", "prompt", "expected_concepts", "manual", "excluded_documents"}
    targets = handwritten_targets()
    topics = {item["topic"] for item in questions}
    for needed in ("Bayes filter", "covariance", "particle filter", "MDP value iteration", "bearing-only EKF-SLAM"):
        if needed not in topics:
            errors.append(f"missing topic {needed}")
    if not any(item.get("expects_clarification") for item in questions):
        errors.append("no ambiguous question is marked expects_clarification")
    for question in questions:
        missing = required - set(question)
        if missing:
            errors.append(f"{question.get('id')} missing {sorted(missing)}")
        if question.get("reference_tool"):
            run = execute(question["reference_tool"], question["reference_arguments"])
            if not run.ok:
                errors.append(f"{question['id']} reference tool failed: {run.error}")
                continue
            actual = run.output[question["reference_key"]]
            expected = targets[question["id"]]
            if not _close(actual, expected):
                errors.append(f"{question['id']} produced {actual}, handwritten target is {expected}")
    return errors


def check_multiturn_state() -> list[str]:
    prompts = [json.loads(line)["prompt"] for line in MULTITURN.read_text(encoding="utf-8").splitlines() if line.strip()]
    problem = ProblemState()
    states = []
    for prompt in prompts:
        problem = apply_user_text(problem, prompt, "")
        states.append(ProblemState.from_dict(problem.to_dict()))
    errors = []
    first = states[0].state_variables
    if first != ["robot_x", "robot_y", "landmark_1_x", "landmark_1_y", "landmark_2_x", "landmark_2_y"]:
        errors.append(f"initial state was {first}")
    if "vx" in first or "robot_theta" in first:
        errors.append("velocity or heading was added without being established")
    for follow in states[1:4]:
        if follow.state_variables != first:
            errors.append("a follow-up question changed the state before the assumptions changed")
    if "robot_theta" not in states[4].state_variables:
        errors.append("rotation did not add heading to the state")
    if not states[4].stale_results or states[4].version <= states[3].version:
        errors.append("rotation did not invalidate the previous formulation")
    if states[5].state_variables != states[4].state_variables:
        errors.append("the Jacobian follow-up replaced the updated state")
    if any(name in states[4].control_variables for name in ("omega", "torque")):
        errors.append("yaw rate or torque was invented while the question left it open")
    return errors


def run_benchmark(settings=None, live: bool = False, limit: int | None = None, ablation: str = "A") -> int:
    errors = check_questions() + check_multiturn_state()
    if errors:
        print("Deterministic checks failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Deterministic checks passed for {len(load_questions())} questions and the six-turn state script.")
    print("Manual grading fields are unfilled. No open-ended score was invented.")
    print("Ablations: " + ", ".join(f"{key}={value['retrieval_mode'] if value['retrieval_enabled'] else 'no-rag'}/tools={value['tools_enabled']}" for key, value in ABLATIONS.items()))
    if not live:
        print("Live GPT-OSS ablations were not run. Use --live --limit N --ablation A|B|C|D|E|F.")
        return 0
    if settings is None:
        print("Live mode needs settings.", flush=True)
        return 2
    if ablation not in ABLATIONS:
        print(f"Unknown ablation {ablation}")
        return 2
    return _live(settings, ablation, limit)


def _live(settings, ablation: str, limit: int | None) -> int:
    from dataclasses import replace
    from datetime import datetime, timezone

    from robotutor.core import Tutor
    from robotutor.ollama_client import OllamaClient

    chosen = ABLATIONS[ablation]
    configured = replace(
        settings,
        retrieval_enabled=chosen["retrieval_enabled"],
        tools_enabled=chosen["tools_enabled"],
        retrieval_mode=chosen["retrieval_mode"],
        mode="solve",
    )
    client = OllamaClient(configured.base_url, configured.timeout_seconds)
    questions = load_questions()
    if limit is not None:
        questions = questions[:limit]
    output_dir = configured.resolved_storage_dir() / "benchmarks" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing raw responses to {output_dir}")
    for question in questions:
        tutor = Tutor(configured, client=client)
        tutor.categories = chosen["categories"]
        tutor.new_conversation()
        result = tutor.reply(question["prompt"])
        payload = {
            "id": question["id"],
            "ablation": ablation,
            "model": configured.model,
            "context_length": configured.context_length,
            "reasoning_effort": configured.reasoning_effort,
            "max_output_tokens": configured.max_output_tokens,
            "retrieval_mode": configured.retrieval_mode if configured.retrieval_enabled else "off",
            "content": result.content,
            "status": result.status,
            "warning": result.warning,
            "citations": result.citations,
            "tool_runs": result.tool_runs,
            "metrics": result.metrics,
            "manual": question["manual"],
        }
        (output_dir / f"{question['id']}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        speed = None
        if result.metrics and result.metrics[-1].get("tokens_per_second") is not None:
            speed = f"{result.metrics[-1]['tokens_per_second']:.2f} tokens/s"
        print(f"{question['id']}: {result.status} {speed or ''}")
    print("Live responses saved. Correctness of open-ended answers still requires manual grading.")
    return 0
