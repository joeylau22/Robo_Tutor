"""Allowlisted mathematical tools.

Only names in this registry can run. The model cannot supply a function name,
a shell command, or a code string that escapes the list.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from robotutor.math import covariance, kalman, mdp, particles, probability, slam, symbolic

MAX_ARGUMENT_BYTES = 100_000


class ToolNotAllowed(ValueError):
    pass


class ToolInputError(ValueError):
    pass


@dataclass
class ToolRun:
    name: str
    arguments: dict
    output: dict | None
    error: str | None
    seconds: float
    ok: bool

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "output": self.output,
            "error": self.error,
            "seconds": self.seconds,
            "ok": self.ok,
            "origin": "deterministic",
        }


def _vec(max_items: int = 64) -> dict:
    return {"type": "array", "items": {"type": "number"}, "maxItems": max_items}


def _mat(max_n: int = 32) -> dict:
    return {
        "type": "array",
        "maxItems": max_n,
        "items": {"type": "array", "items": {"type": "number"}, "maxItems": max_n},
    }


def _obj(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def validate_schema(instance: Any, schema: dict, path: str = "arguments") -> None:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(instance, dict):
            raise ToolInputError(f"{path} must be an object")
        properties = schema.get("properties") or {}
        extra = set(instance) - set(properties)
        additional = schema.get("additionalProperties", True)
        if additional is False and extra:
            raise ToolInputError(f"unexpected arguments: {sorted(extra)}")
        for key in schema.get("required") or []:
            if key not in instance:
                raise ToolInputError(f"missing argument {key}")
        for key, value in instance.items():
            if key in properties:
                validate_schema(value, properties[key], f"{path}.{key}")
            elif isinstance(additional, dict):
                validate_schema(value, additional, f"{path}.{key}")
        return
    if expected == "array":
        if not isinstance(instance, list):
            raise ToolInputError(f"{path} must be an array")
        max_items = schema.get("maxItems")
        if max_items is not None and len(instance) > max_items:
            raise ToolInputError(f"{path} exceeds {max_items} items")
        item_schema = schema.get("items")
        if item_schema and item_schema != {}:
            for index, value in enumerate(instance):
                if item_schema.get("type") == "object" and not item_schema.get("properties"):
                    if not isinstance(value, dict):
                        raise ToolInputError(f"{path}[{index}] must be an object")
                    continue
                validate_schema(value, item_schema, f"{path}[{index}]")
        return
    if expected == "number":
        if isinstance(instance, bool) or not isinstance(instance, (int, float)):
            raise ToolInputError(f"{path} must be a number")
        return
    if expected == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            raise ToolInputError(f"{path} must be an integer")
        return
    if expected == "string":
        if not isinstance(instance, str):
            raise ToolInputError(f"{path} must be a string")
        if schema.get("enum") and instance not in schema["enum"]:
            raise ToolInputError(f"{path} must be one of {schema['enum']}")
        if schema.get("maxLength") and len(instance) > schema["maxLength"]:
            raise ToolInputError(f"{path} is too long")
        return
    if expected == "boolean":
        if not isinstance(instance, bool):
            raise ToolInputError(f"{path} must be a boolean")
        return
    raise ToolInputError(f"unsupported schema at {path}")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict
    function: Callable


def _spec(name, description, schema, function) -> ToolSpec:
    if name in {"python", "browser.search", "browser.open", "browser.find"}:
        raise RuntimeError(f"refusing built-in tool name {name}")
    return ToolSpec(name, description, schema, function)


def _tools() -> dict[str, ToolSpec]:
    specs = [
        _spec(
            "bayes_update",
            "Normalize prior times likelihood for a discrete distribution.",
            _obj({"prior": _vec(), "likelihood": _vec()}, ["prior", "likelihood"]),
            probability.bayes_update,
        ),
        _spec(
            "normalize_probabilities",
            "Normalize non-negative weights.",
            _obj({"weights": _vec()}, ["weights"]),
            probability.normalize_probabilities,
        ),
        _spec(
            "gaussian_pdf",
            "Univariate Gaussian density. This is not a Kalman update and does not return a Jacobian, innovation, or posterior.",
            _obj({"x": {"type": "number"}, "mean": {"type": "number"}, "variance": {"type": "number"}}, ["x", "mean", "variance"]),
            probability.gaussian_pdf,
        ),
        _spec(
            "gaussian_logpdf",
            "Univariate Gaussian log-density. Not an EKF update: it does not return a Jacobian, innovation, Kalman gain, or posterior.",
            _obj({"x": {"type": "number"}, "mean": {"type": "number"}, "variance": {"type": "number"}}, ["x", "mean", "variance"]),
            probability.gaussian_logpdf,
        ),
        _spec(
            "multivariate_gaussian_logpdf",
            "Multivariate Gaussian log-density. covariance must be symmetric positive definite.",
            _obj({"x": _vec(), "mean": _vec(), "covariance": _mat()}, ["x", "mean", "covariance"]),
            probability.multivariate_gaussian_logpdf,
        ),
        _spec(
            "normalize_log_weights",
            "Normalize weights in log space.",
            _obj({"log_weights": _vec()}, ["log_weights"]),
            probability.normalize_log_weights,
        ),
        _spec(
            "conditional_probability",
            "Compute P(event|condition) = P(event and condition) / P(condition).",
            _obj(
                {"event_and_condition": {"type": "number"}, "condition": {"type": "number"}},
                ["event_and_condition", "condition"],
            ),
            probability.conditional_probability,
        ),
        _spec(
            "occupancy_log_odds_update",
            "Binary occupancy log-odds update l + inverse_sensor_log_odds - prior_log_odds.",
            _obj(
                {
                    "log_odds": {"type": "number"},
                    "measurement_log_odds": {"type": "number"},
                    "prior_log_odds": {"type": "number"},
                },
                ["log_odds", "measurement_log_odds"],
            ),
            probability.occupancy_log_odds_update,
        ),
        _spec(
            "covariance_from_correlations",
            "Build covariance with Cov_ij = rho_ij * sigma_i * sigma_j. Does not repair invalid matrices.",
            _obj(
                {"standard_deviations": _vec(), "correlation_matrix": _mat()},
                ["standard_deviations", "correlation_matrix"],
            ),
            covariance.covariance_from_correlations,
        ),
        _spec(
            "covariance_to_correlation",
            "Convert a covariance matrix to standard deviations and correlations.",
            _obj({"covariance": _mat()}, ["covariance"]),
            covariance.covariance_to_correlation,
        ),
        _spec(
            "check_covariance",
            "Report symmetry, eigenvalues, and positive-semidefinite status without modifying the matrix.",
            _obj({"covariance": _mat()}, ["covariance"]),
            covariance.check_covariance,
        ),
        _spec(
            "predict_covariance",
            "Propagate covariance. Q is state-space noise unless process_noise_is_state_space is false.",
            _obj(
                {
                    "P": _mat(),
                    "F": _mat(),
                    "Q": _mat(),
                    "B": _mat(),
                    "process_noise_is_state_space": {"type": "boolean"},
                },
                ["P", "F", "Q"],
            ),
            covariance.predict_covariance,
        ),
        _spec(
            "block_diagonal_covariance",
            "Assemble a block-diagonal covariance.",
            _obj({"blocks": {"type": "array", "maxItems": 8, "items": _mat()}}, ["blocks"]),
            covariance.block_diagonal_covariance,
        ),
        _spec(
            "state_covariance_augmentation",
            "Append a new covariance block, with an optional cross-covariance.",
            _obj(
                {"covariance": _mat(), "new_covariance": _mat(), "cross_covariance": _mat()},
                ["covariance", "new_covariance"],
            ),
            covariance.state_covariance_augmentation,
        ),
        _spec(
            "differentiate",
            "Differentiate structured expression nodes with SymPy. Strings and code are rejected.",
            _obj(
                {
                    "expressions": {"type": "array", "maxItems": 16, "items": {"type": "object"}},
                    "symbols": {"type": "array", "maxItems": 32, "items": {"type": "string", "maxLength": 32}},
                    "variables": {"type": "array", "maxItems": 32, "items": {"type": "string", "maxLength": 32}},
                    "values": {"type": "object", "additionalProperties": {"type": "number"}},
                },
                ["expressions", "symbols", "variables"],
            ),
            symbolic.differentiate,
        ),
        _spec(
            "motion_model",
            "Jacobian of a named verified motion or measurement template. Suitability is a separate decision.",
            _obj(
                {
                    "name": {
                        "type": "string",
                        "enum": [
                            "scalar_angle_integration",
                            "translation_2d",
                            "unicycle",
                            "bicycle",
                            "range",
                            "bearing",
                            "gravity_projection",
                            "static_landmark",
                            "dynamic_landmark",
                        ],
                    }
                },
                ["name"],
            ),
            symbolic.motion_model,
        ),
        _spec(
            "kalman_predict",
            "Linear prediction x'=F x + B u and the matching covariance update.",
            _obj(
                {
                    "x": _vec(),
                    "P": _mat(),
                    "F": _mat(),
                    "Q": _mat(),
                    "B": _mat(),
                    "u": _vec(),
                    "process_noise_is_state_space": {"type": "boolean"},
                },
                ["x", "P", "F", "Q"],
            ),
            kalman.kalman_predict,
        ),
        _spec(
            "ekf_covariance_predict",
            "EKF covariance prediction from Jacobians. Does not predict a nonlinear mean.",
            _obj(
                {
                    "P": _mat(),
                    "F": _mat(),
                    "Q": _mat(),
                    "B": _mat(),
                    "process_noise_is_state_space": {"type": "boolean"},
                },
                ["P", "F", "Q"],
            ),
            kalman.ekf_covariance_predict,
        ),
        _spec(
            "innovation",
            "Compute z - predicted_z. Wrap only components listed in angular_indices into [-pi, pi).",
            _obj(
                {
                    "z": _vec(),
                    "predicted_z": _vec(),
                    "angular_indices": {"type": "array", "items": {"type": "integer"}, "maxItems": 16},
                },
                ["z", "predicted_z"],
            ),
            kalman.innovation,
        ),
        _spec(
            "innovation_covariance",
            "Compute H P H^T + R.",
            _obj({"P_pred": _mat(), "H": _mat(), "R": _mat()}, ["P_pred", "H", "R"]),
            kalman.innovation_covariance,
        ),
        _spec(
            "kalman_gain",
            "Compute the Kalman gain with a linear solve.",
            _obj({"P_pred": _mat(), "H": _mat(), "R": _mat()}, ["P_pred", "H", "R"]),
            kalman.kalman_gain,
        ),
        _spec(
            "ekf_update",
            "Joseph-form measurement update from a predicted state, H, R, and an innovation.",
            _obj(
                {
                    "x_pred": _vec(),
                    "P_pred": _mat(),
                    "H": _mat(),
                    "R": _mat(),
                    "innovation_vector": _vec(),
                },
                ["x_pred", "P_pred", "H", "R", "innovation_vector"],
            ),
            kalman.ekf_update,
        ),
        _spec(
            "wrap_angle",
            "Wrap radians into [-pi, pi). Do not use this on non-angular quantities.",
            _obj({"angle": {"type": "number"}}, ["angle"]),
            lambda angle: {"wrapped": symbolic_wrap(angle), "interval": "[-pi, pi)"},
        ),
        _spec(
            "bearing_measurement",
            "Predicted bearing. landmark_index is zero-based and layout must be explicit.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout"],
            ),
            slam.bearing_measurement,
        ),
        _spec(
            "bearing_jacobian",
            "Analytic bearing Jacobian for an explicit SLAM state layout.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout"],
            ),
            slam.bearing_jacobian,
        ),
        _spec(
            "range_measurement",
            "Predicted range. landmark_index is zero-based.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout"],
            ),
            slam.range_measurement,
        ),
        _spec(
            "range_bearing_measurement",
            "Predicted range and bearing, in that order.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout"],
            ),
            slam.range_bearing_measurement,
        ),
        _spec(
            "range_bearing_jacobian",
            "Stacked range and bearing Jacobian. For a full bearing-only EKF update, use bearing_only_ekf_update instead of this plus a separate likelihood.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout"],
            ),
            slam.range_bearing_jacobian,
        ),
        _spec(
            "bearing_only_ekf_update",
            "Bearing-only EKF measurement update. Returns the predicted bearing, full measurement Jacobian, wrapped innovation, innovation covariance, Kalman gain, posterior state, and Joseph-form posterior covariance. landmark_index is zero-based; landmark_number is the one-based label in the problem (landmark 2 is index 1). Do not use a Gaussian log-pdf in place of this update.",
            _obj(
                {
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "measured_bearing": {"type": "number"},
                    "landmark_index": {"type": "integer"},
                    "landmark_number": {"type": "integer"},
                    "state": _vec(),
                    "robot_position": _vec(),
                    "landmark_positions": {"type": "array", "maxItems": 32},
                    "heading": {"type": "number"},
                    "P_pred": _mat(),
                    "covariance_scale": {"type": "number"},
                    "R": _mat(),
                    "measurement_variance": {"type": "number"},
                },
                ["layout", "measured_bearing"],
            ),
            slam.bearing_only_ekf_update,
        ),
        _spec(
            "sifting_matrix",
            "Matrix S with shape (len(indices), state_dimension) such that S @ state selects indices.",
            _obj(
                {
                    "state_dimension": {"type": "integer"},
                    "indices": {"type": "array", "items": {"type": "integer"}, "maxItems": 64},
                },
                ["state_dimension", "indices"],
            ),
            slam.sifting_matrix,
        ),
        _spec(
            "landmark_measurement_prediction",
            "Measurement and Jacobian for bearing, range, or range_bearing.",
            _obj(
                {
                    "state": _vec(),
                    "landmark_index": {"type": "integer"},
                    "layout": {"type": "string", "enum": ["xy_fixed_heading", "xytheta"]},
                    "model": {"type": "string", "enum": ["bearing", "range", "range_bearing"]},
                    "heading": {"type": "number"},
                },
                ["state", "landmark_index", "layout", "model"],
            ),
            slam.landmark_measurement_prediction,
        ),
        _spec(
            "particle_propagation",
            "Propagate particles with a named motion model and one application of process noise.",
            _obj(
                {
                    "particles": _mat(200),
                    "model": {"type": "string", "enum": ["static", "xy_velocity", "unicycle"]},
                    "control": _vec(8),
                    "process_noise_std": _vec(16),
                    "seed": {"type": "integer"},
                },
                ["particles", "model"],
            ),
            particles.particle_propagation,
        ),
        _spec(
            "gaussian_particle_likelihood",
            "Scalar Gaussian likelihood of one particle state component.",
            _obj(
                {
                    "particles": _mat(200),
                    "measurement": {"type": "number"},
                    "variance": {"type": "number"},
                    "component_index": {"type": "integer"},
                },
                ["particles", "measurement", "variance"],
            ),
            particles.gaussian_particle_likelihood,
        ),
        _spec(
            "normalize_particle_weights",
            "Normalize particle weights, optionally multiplying a prior weight by a likelihood.",
            _obj(
                {"weights": _vec(20000), "log_weights": _vec(20000), "prior_weights": _vec(20000)},
                [],
            ),
            particles.normalize_particle_weights,
        ),
        _spec(
            "effective_sample_size",
            "Effective sample size of normalized weights.",
            _obj({"weights": _vec(20000)}, ["weights"]),
            particles.effective_sample_size,
        ),
        _spec(
            "multinomial_resampling",
            "Multinomial resampling. Optional seed for reproducibility.",
            _obj({"weights": _vec(20000), "seed": {"type": "integer"}, "particles": _mat(200)}, ["weights"]),
            particles.multinomial_resampling,
        ),
        _spec(
            "systematic_resampling",
            "Systematic resampling.",
            _obj({"weights": _vec(20000), "seed": {"type": "integer"}, "particles": _mat(200)}, ["weights"]),
            particles.systematic_resampling,
        ),
        _spec(
            "stratified_resampling",
            "Stratified resampling.",
            _obj({"weights": _vec(20000), "seed": {"type": "integer"}, "particles": _mat(200)}, ["weights"]),
            particles.stratified_resampling,
        ),
        _spec(
            "bellman_action_values",
            "Action values under an explicit reward convention.",
            _obj(
                {
                    "values": _vec(400),
                    "transitions": {"type": "array", "maxItems": 400},
                    "rewards": _mat(400),
                    "gamma": {"type": "number"},
                    "reward_convention": {"type": "string", "enum": ["standard", "discount_reward_and_successor"]},
                    "terminals": {"type": "array", "items": {"type": "integer"}, "maxItems": 400},
                },
                ["values", "transitions", "rewards", "gamma"],
            ),
            mdp.bellman_action_values,
        ),
        _spec(
            "bellman_backup",
            "One Bellman backup: max over actions.",
            _obj(
                {
                    "values": _vec(400),
                    "transitions": {"type": "array", "maxItems": 400},
                    "rewards": _mat(400),
                    "gamma": {"type": "number"},
                    "reward_convention": {"type": "string", "enum": ["standard", "discount_reward_and_successor"]},
                    "terminals": {"type": "array", "items": {"type": "integer"}, "maxItems": 400},
                },
                ["values", "transitions", "rewards", "gamma"],
            ),
            mdp.bellman_backup,
        ),
        _spec(
            "value_iteration",
            "Value iteration for a finite MDP.",
            _obj(
                {
                    "transitions": {"type": "array", "maxItems": 400},
                    "rewards": _mat(400),
                    "gamma": {"type": "number"},
                    "tolerance": {"type": "number"},
                    "max_iterations": {"type": "integer"},
                    "reward_convention": {"type": "string", "enum": ["standard", "discount_reward_and_successor"]},
                    "terminals": {"type": "array", "items": {"type": "integer"}, "maxItems": 400},
                    "record_history": {"type": "boolean"},
                },
                ["transitions", "rewards", "gamma"],
            ),
            mdp.value_iteration,
        ),
        _spec(
            "extract_greedy_policy",
            "Greedy policy from action values. Ties use the lowest action index.",
            _obj({"action_values": _mat(400)}, ["action_values"]),
            mdp.extract_greedy_policy,
        ),
        _spec(
            "policy_evaluation",
            "Iterative evaluation of a fixed policy.",
            _obj(
                {
                    "policy": {"type": "array", "items": {"type": "integer"}, "maxItems": 400},
                    "transitions": {"type": "array", "maxItems": 400},
                    "rewards": _mat(400),
                    "gamma": {"type": "number"},
                    "tolerance": {"type": "number"},
                    "max_iterations": {"type": "integer"},
                    "reward_convention": {"type": "string", "enum": ["standard", "discount_reward_and_successor"]},
                    "terminals": {"type": "array", "items": {"type": "integer"}, "maxItems": 400},
                },
                ["policy", "transitions", "rewards", "gamma"],
            ),
            mdp.policy_evaluation,
        ),
    ]
    return {spec.name: spec for spec in specs}


def symbolic_wrap(angle: float) -> float:
    from robotutor.math.angles import wrap_angle

    return float(wrap_angle(angle))


REGISTRY = _tools()


def list_tools() -> list[dict]:
    return [{"name": spec.name, "description": spec.description} for spec in REGISTRY.values()]


def openai_tool_specs() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.schema,
            },
        }
        for spec in REGISTRY.values()
    ]


def execute(name: str, arguments: dict | None) -> ToolRun:
    started = time.perf_counter()
    if not isinstance(name, str) or name not in REGISTRY:
        return ToolRun(name=str(name), arguments=arguments or {}, output=None, error="tool is not registered", seconds=0.0, ok=False)
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return ToolRun(name=name, arguments={}, output=None, error="arguments must be an object", seconds=0.0, ok=False)
    try:
        encoded = json.dumps(arguments)
    except TypeError as exc:
        return ToolRun(name=name, arguments={}, output=None, error=f"arguments are not JSON data: {exc}", seconds=0.0, ok=False)
    if len(encoded.encode("utf-8")) > MAX_ARGUMENT_BYTES:
        return ToolRun(name=name, arguments={"_omitted": True}, output=None, error="arguments exceed the size limit", seconds=0.0, ok=False)
    try:
        validate_schema(arguments, REGISTRY[name].schema)
        output = REGISTRY[name].function(**arguments)
        if not isinstance(output, dict):
            output = {"result": output}
    except Exception as exc:
        return ToolRun(
            name=name,
            arguments=arguments,
            output=None,
            error=f"{exc.__class__.__name__}: {exc}",
            seconds=time.perf_counter() - started,
            ok=False,
        )
    return ToolRun(
        name=name,
        arguments=arguments,
        output=output,
        error=None,
        seconds=time.perf_counter() - started,
        ok=True,
    )
