"""Candidate problem formulations and lightweight conversation state.

Template suggestions are hypotheses. They are not applied as facts when the
problem leaves the modeling choice open.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_STRING_LIST_FIELDS = (
    "state_variables",
    "control_variables",
    "measurement_variables",
    "assumptions",
    "missing_information",
    "formulas",
    "unresolved",
)
_RESET = {"/reset", "reset", "reset problem", "start over", "new problem"}
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class Formulation:
    algorithm: str | None = None
    state_variables: list[str] = field(default_factory=list)
    state_dimension: int | None = None
    control_variables: list[str] = field(default_factory=list)
    control_dimension: int | None = None
    measurement_variables: list[str] = field(default_factory=list)
    measurement_dimension: int | None = None
    assumptions: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    next_step: str = ""
    formulas: list[str] = field(default_factory=list)
    source: str = "unset"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProblemState:
    statement: str = ""
    topic: str = ""
    assumptions: list[str] = field(default_factory=list)
    state_variables: list[str] = field(default_factory=list)
    control_variables: list[str] = field(default_factory=list)
    measurement_variables: list[str] = field(default_factory=list)
    formulas: list[str] = field(default_factory=list)
    known_values: dict = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    formulation: dict | None = None
    version: int = 1
    stale_results: bool = False
    confirmed: bool = False
    user_edited: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict | None) -> "ProblemState":
        payload = payload or {}
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in payload.items() if key in known})


def validate_formulation(payload: dict) -> list[str]:
    errors = []
    if not isinstance(payload, dict):
        return ["formulation must be an object"]
    pairs = (
        ("state_variables", "state_dimension"),
        ("control_variables", "control_dimension"),
        ("measurement_variables", "measurement_dimension"),
    )
    for names_key, dim_key in pairs:
        names = payload.get(names_key) or []
        dimension = payload.get(dim_key)
        if names and not isinstance(names, list):
            errors.append(f"{names_key} must be a list")
            continue
        if names and any(not isinstance(item, str) or not item.strip() for item in names):
            errors.append(f"{names_key} must contain non-empty names")
        if names and len(names) != len(set(names)):
            errors.append(f"{names_key} contains a duplicate")
        if dimension is not None and (isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0):
            errors.append(f"{dim_key} must be a non-negative integer")
            continue
        if names and dimension is None:
            errors.append(f"{dim_key} is missing")
        elif dimension is not None and len(names) != dimension:
            errors.append(
                f"{names_key} lists {len(names)} names but {dim_key} is {dimension}"
            )
    return errors


def formulation_from_payload(payload: dict, source: str) -> Formulation:
    formulation = Formulation(source=source)
    for key in (
        "algorithm",
        "next_step",
        "state_dimension",
        "control_dimension",
        "measurement_dimension",
    ):
        if key in payload:
            setattr(formulation, key, payload[key])
    for key in _STRING_LIST_FIELDS:
        if key in payload and key in formulation.__dataclass_fields__:
            setattr(formulation, key, list(payload[key]))
    return formulation


def _bearings_to_unknown_landmarks(lowered: str) -> bool:
    """Bearings of landmarks the problem calls unknown, without requiring the word SLAM.

    A range mentioned in the same problem is left alone, so a range-bearing
    question is not relabeled as bearing-only.
    """

    if "bearing" not in lowered:
        return False
    if not re.search(r"unknown(?:\s+\w+){0,3}\s+landmarks?", lowered):
        return False
    if "range" in lowered and "bearing-only" not in lowered and "bearing only" not in lowered:
        return False
    return True


def detect_topic(text: str) -> str:
    lowered = text.lower()
    if "occupancy" in lowered:
        return "occupancy grid"
    if "value iteration" in lowered or "markov decision" in lowered or re.search(r"\bmdp\b", lowered):
        return "MDP value iteration"
    if "particle" in lowered:
        return "particle filter"
    if "graph-slam" in lowered or "graph slam" in lowered or "factor graph" in lowered:
        return "graph SLAM"
    if "ukf" in lowered or "unscented" in lowered:
        return "unscented Kalman filter"
    if ("range" in lowered and "bearing" in lowered and "slam" in lowered) and "bearing-only" not in lowered and "bearing only" not in lowered:
        return "range-bearing EKF-SLAM"
    if (
        "bearing-only" in lowered
        or "bearing only" in lowered
        or ("bearing" in lowered and "slam" in lowered)
        or _bearings_to_unknown_landmarks(lowered)
    ):
        return "bearing-only EKF-SLAM"
    if "extended kalman" in lowered or re.search(r"\bekf\b", lowered):
        return "extended Kalman filter"
    if "kalman" in lowered:
        return "Kalman filter"
    if "covariance" in lowered or "correlation" in lowered:
        return "covariance"
    if "bayes" in lowered:
        return "Bayes filter"
    return ""


def _landmark_count(text: str) -> int | None:
    match = re.search(
        r"\b(\d+|one|two|three|four|five|six)\s+(?:(?:unknown|stationary|static|fixed|distinct|planar)\s+)*landmarks?\b",
        text.lower(),
    )
    if not match:
        return None
    raw = match.group(1)
    return int(raw) if raw.isdigit() else _COUNT_WORDS[raw]


def _velocity_is_measured(text: str) -> bool:
    lowered = text.lower()
    phrases = (
        "measured velocity",
        "measured velocities",
        "velocity is measured",
        "velocities are measured",
        "known velocity",
        "known velocities",
        "velocity control",
        "as a control",
        "as control",
    )
    return any(phrase in lowered for phrase in phrases)


def _heading_known(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in ("heading is known", "known heading", "fixed heading", "heading is fixed", "does not rotate", "constant heading")
    )


def _heading_unknown(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "robot rotates",
            "if the robot rotates",
            "heading is unknown",
            "unknown heading",
            "heading unknown",
            "orientation is unknown",
            "robot turns",
        )
    )


def suggest_formulation(text: str) -> Formulation | None:
    lowered = text.lower()
    gyro = any(word in lowered for word in ("gyro", "gyroscope", "imu", "accelerometer"))
    mentions_control = "control" in lowered
    mentions_measurement = "measur" in lowered
    if gyro and mentions_control and mentions_measurement and (" or " in lowered or "either" in lowered or "could" in lowered):
        return Formulation(
            algorithm=None,
            missing_information=[
                "The gyro can be a control in an angle estimator or a measurement in an estimator that includes angular velocity. The problem does not choose one."
            ],
            next_step="Ask which quantity is being estimated before selecting a state.",
            source="template",
        )
    if gyro and "accelerometer" in lowered and "bearing" not in lowered:
        return Formulation(
            algorithm=None,
            missing_information=[
                "A gyro-plus-accelerometer problem can use angle as the state and the gyro as a control, or it can estimate angular velocity. Neither formulation is forced."
            ],
            next_step="Ask what is unknown before writing the motion model.",
            source="template",
        )
    bearing_only = (
        "bearing-only" in lowered
        or "bearing only" in lowered
        or ("bearing" in lowered and "slam" in lowered and "range-bearing" not in lowered and "range and bearing" not in lowered)
        or _bearings_to_unknown_landmarks(lowered)
    )
    range_bearing = (
        "range" in lowered
        and "bearing" in lowered
        and "slam" in lowered
        and "bearing-only" not in lowered
        and "bearing only" not in lowered
    )
    if not bearing_only and not range_bearing:
        topic = detect_topic(text)
        if not topic:
            return None
        return Formulation(algorithm=topic, next_step="Identify the unknown state before calculating.", source="template")
    count = _landmark_count(text)
    missing = []
    assumptions = ["Landmarks are stationary unless the problem says otherwise."]
    if count is None:
        missing.append("How many landmarks are in the state?")
        count = 0
    state = ["robot_x", "robot_y"]
    heading_in_state = _heading_unknown(text) and not _heading_known(text)
    if heading_in_state:
        state.append("robot_theta")
        assumptions.append("Heading is an unknown state component.")
    elif _heading_known(text):
        assumptions.append("Heading is known and is not part of the state.")
    else:
        missing.append("Is heading known and fixed, or does it need to be estimated?")
    for index in range(1, count + 1):
        state.extend([f"landmark_{index}_x", f"landmark_{index}_y"])
    if count:
        assumptions.append("Tool landmark indexes are zero-based: landmark_1 is index 0.")
    controls: list[str] = []
    if _velocity_is_measured(text):
        controls = ["vx", "vy"]
        assumptions.append("Measured translational velocity is a control, not a state.")
    else:
        missing.append("Is translational velocity measured, and therefore a control, or does it need to be estimated?")
    if heading_in_state:
        missing.append("Is yaw rate measured, and therefore a control, or is it unknown?")
    measurements = ["range", "bearing"] if range_bearing else ["bearing"]
    algorithm = "range-bearing EKF-SLAM" if range_bearing else "bearing-only EKF-SLAM"
    formulas = []
    if not range_bearing:
        formulas.append("template: bearing = atan2(landmark_y - robot_y, landmark_x - robot_x) - heading")
    else:
        formulas.append("template: range and bearing to a landmark in the plane")
    return Formulation(
        algorithm=algorithm,
        state_variables=state,
        state_dimension=len(state),
        control_variables=controls,
        control_dimension=len(controls),
        measurement_variables=measurements,
        measurement_dimension=len(measurements),
        assumptions=assumptions,
        missing_information=missing,
        next_step="Confirm the state before differentiating the measurement model.",
        formulas=formulas,
        source="template",
    )


def _apply_suggestion(problem: ProblemState, suggestion: Formulation) -> None:
    if problem.user_edited:
        problem.formulation = suggestion.to_dict()
        return
    problem.topic = suggestion.algorithm or problem.topic
    problem.state_variables = list(suggestion.state_variables)
    problem.control_variables = list(suggestion.control_variables)
    problem.measurement_variables = list(suggestion.measurement_variables)
    problem.assumptions = list(suggestion.assumptions)
    problem.unresolved = list(suggestion.missing_information)
    problem.formulas = list(suggestion.formulas)
    problem.formulation = suggestion.to_dict()
    problem.confirmed = False


def is_confirmation(text: str, previous_assistant: str) -> bool:
    if len(text) > 160:
        return False
    if not previous_assistant or "confirm" not in previous_assistant.lower():
        return False
    return bool(
        re.search(
            r"\b(yes|correct|confirmed|proceed|go ahead|that(?:'s| is) right|looks right)\b",
            text,
            re.IGNORECASE,
        )
    )


def apply_user_text(problem: ProblemState, text: str, previous_assistant: str = "") -> ProblemState:
    raw = text.strip()
    lowered = raw.lower()
    if lowered in _RESET or lowered.startswith("/reset"):
        return ProblemState()
    if raw.lower().startswith("new problem"):
        remainder = raw.split(maxsplit=2)[-1] if len(raw.split()) > 2 else ""
        fresh = ProblemState()
        if remainder and remainder.lower() not in _RESET:
            return apply_user_text(fresh, remainder, "")
        return fresh
    if is_confirmation(raw, previous_assistant) and (problem.formulation or problem.state_variables):
        problem.confirmed = True
        return problem
    if not problem.statement and len(raw) >= 40:
        problem.statement = raw
        problem.topic = detect_topic(raw)
        suggestion = suggest_formulation(raw)
        if suggestion is not None:
            _apply_suggestion(problem, suggestion)
            if suggestion.algorithm:
                problem.topic = suggestion.algorithm
        return problem
    if problem.statement and _heading_unknown(lowered) and problem.state_variables and not problem.user_edited:
        if "robot_theta" not in problem.state_variables:
            if "robot_y" in problem.state_variables:
                index = problem.state_variables.index("robot_y") + 1
                problem.state_variables.insert(index, "robot_theta")
            else:
                problem.state_variables.append("robot_theta")
        problem.assumptions = [
            item
            for item in problem.assumptions
            if "heading is known" not in item.lower() and "fixed heading" not in item.lower()
        ]
        if not any("unknown state component" in item.lower() for item in problem.assumptions):
            problem.assumptions.append("Heading is an unknown state component.")
        if not any("yaw rate" in item.lower() for item in problem.unresolved):
            problem.unresolved.append("Is yaw rate measured, and therefore a control, or is it unknown?")
        problem.confirmed = False
        problem.stale_results = True
        problem.version += 1
        if problem.formulation is not None:
            problem.formulation = dict(problem.formulation)
            problem.formulation["state_variables"] = list(problem.state_variables)
            problem.formulation["state_dimension"] = len(problem.state_variables)
            problem.formulation["assumptions"] = list(problem.assumptions)
            problem.formulation["missing_information"] = list(problem.unresolved)
        return problem
    if problem.statement and _heading_known(lowered) and "robot_theta" in problem.state_variables and not problem.user_edited:
        problem.state_variables = [item for item in problem.state_variables if item != "robot_theta"]
        problem.assumptions.append("Heading is known and is not part of the state.")
        problem.confirmed = False
        problem.stale_results = True
        problem.version += 1
        if problem.formulation is not None:
            problem.formulation = dict(problem.formulation)
            problem.formulation["state_variables"] = list(problem.state_variables)
            problem.formulation["state_dimension"] = len(problem.state_variables)
        return problem
    if not problem.topic:
        problem.topic = detect_topic(raw)
    return problem


def should_hold_for_confirmation(mode: str, problem: ProblemState, enabled: bool) -> bool:
    if not enabled or problem.confirmed or problem.user_edited:
        return False
    if mode not in {"derive", "solve"}:
        return False
    dimension = 0
    if problem.formulation and problem.formulation.get("state_dimension"):
        dimension = int(problem.formulation["state_dimension"])
    elif problem.state_variables:
        dimension = len(problem.state_variables)
    return dimension >= 4


def render_problem_card(problem: ProblemState) -> str:
    formulation = problem.formulation or {}
    lines = [
        "CURRENT PROBLEM STATE",
        f"statement: {problem.statement or '(not set)'}",
        f"topic: {problem.topic or '(not set)'}",
        f"state: {problem.state_variables or formulation.get('state_variables') or []}",
        f"control: {problem.control_variables or []}",
        f"measurement: {problem.measurement_variables or []}",
        f"assumptions: {problem.assumptions or []}",
        f"formulas: {problem.formulas or []}",
        f"known values: {problem.known_values or {}}",
        f"unresolved: {problem.unresolved or []}",
        f"version: {problem.version}",
        f"confirmed: {problem.confirmed}",
        f"stale_results: {problem.stale_results}",
        "This card persists when older chat turns are trimmed.",
        "Template formulas are candidates, not computed results.",
    ]
    if problem.stale_results:
        lines.append("Earlier derived matrices may be invalid because an assumption changed.")
    return "\n".join(lines)
