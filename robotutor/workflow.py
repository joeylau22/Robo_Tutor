"""Track which numerical deliverables a turn still owes the student.

The language model proposes a tool. This module only decides whether the
requested matrices have actually been returned, so an explanation is not
treated as a finished update.
"""

from __future__ import annotations

DELIVERABLES = (
    ("predicted_bearing", ("predicted bearing",)),
    ("measurement_jacobian", ("measurement jacobian", "jacobian")),
    ("innovation_covariance", ("innovation covariance",)),
    ("innovation", ("innovation",)),
    ("kalman_gain", ("kalman gain",)),
    ("posterior_state", ("posterior state",)),
    ("posterior_covariance", ("posterior covariance",)),
)

TOOL_COVERAGE = {
    "bearing_only_ekf_update": {
        "predicted_bearing",
        "measurement_jacobian",
        "innovation",
        "innovation_covariance",
        "kalman_gain",
        "posterior_state",
        "posterior_covariance",
    },
    "bearing_measurement": {"predicted_bearing"},
    "bearing_jacobian": {"predicted_bearing", "measurement_jacobian"},
    "innovation": {"innovation"},
    "innovation_covariance": {"innovation_covariance"},
    "kalman_gain": {"kalman_gain", "innovation_covariance"},
    "ekf_update": {
        "innovation",
        "innovation_covariance",
        "kalman_gain",
        "posterior_state",
        "posterior_covariance",
    },
}


def requested_deliverables(text: str) -> list[str]:
    lowered = (text or "").lower()
    phrases = [(len(phrase), key, phrase) for key, names in DELIVERABLES for phrase in names]
    phrases.sort(reverse=True)
    found: set[str] = set()
    for _length, key, phrase in phrases:
        if key in found or phrase not in lowered:
            continue
        found.add(key)
        lowered = lowered.replace(phrase, " ")
    return [key for key, _names in DELIVERABLES if key in found]


def covered_deliverables(runs) -> set[str]:
    covered: set[str] = set()
    for run in runs:
        ok = run.get("ok") if isinstance(run, dict) else run.ok
        name = run.get("name") if isinstance(run, dict) else run.name
        if ok:
            covered.update(TOOL_COVERAGE.get(name, set()))
    return covered


def missing_deliverables(text: str, runs) -> list[str]:
    covered = covered_deliverables(runs)
    return [item for item in requested_deliverables(text) if item not in covered]


def numerical_bearing_update(text: str) -> bool:
    lowered = (text or "").lower()
    if "bearing" not in lowered:
        return False
    return len(requested_deliverables(text)) >= 4


def continuation_prompt(question: str, missing: list[str]) -> str:
    clipped = (question or "").strip()
    if len(clipped) > 1500:
        clipped = clipped[:1500]
    return (
        "The original question is still unanswered. Do not explain a partial tool result as the finished update.\n"
        "Still required: " + ", ".join(missing) + ".\n"
        "Call bearing_only_ekf_update once. landmark_index is zero-based, so the problem's landmark 2 is index 1. "
        "Pass layout, heading in radians, the predicted state or the robot and landmark positions, "
        "P_pred or covariance_scale, the measured bearing, and R or measurement_variance. "
        "Do not call gaussian_logpdf or gaussian_pdf for this update.\n"
        "Original question:\n" + clipped
    )


def explanation_prompt(question: str, missing: list[str]) -> str:
    clipped = (question or "").strip()
    if len(clipped) > 1500:
        clipped = clipped[:1500]
    if missing:
        gap = (
            "These requested results were not computed: " + ", ".join(missing) + ". "
            "Say that they are missing. Do not invent them."
        )
    else:
        gap = "Every requested matrix below was computed by the deterministic engine. Explain those values. Do not replace them with new arithmetic."
    return gap + "\nOriginal question:\n" + clipped
