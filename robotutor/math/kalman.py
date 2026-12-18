"""Linear Kalman and EKF covariance updates.

State prediction here is linear: x' = F x + B u. An EKF motion model is
generally nonlinear, so ekf_covariance_predict updates only the covariance and
requires Jacobians that were already evaluated at the linearization point.
Prefer a linear solve over an explicit inverse. The Joseph form is used for
the covariance update.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

from robotutor.math.angles import INTERVAL, wrap_angle
from robotutor.math.covariance import predict_covariance
from robotutor.math.util import as_matrix, as_vector, matrix_latex, require_square, symmetry_error, to_list


def _symmetrize_report(matrix: np.ndarray) -> tuple[np.ndarray, str | None]:
    gap = symmetry_error(matrix)
    if 0 < gap <= 1e-8:
        return 0.5 * (matrix + matrix.T), (
            f"symmetrized roundoff below 1e-8; max asymmetry was {gap:.3e}. The input matrix was not changed."
        )
    return matrix, None


def innovation(z, predicted_z, angular_indices=None) -> dict:
    measurement = as_vector(z, "z")
    predicted = as_vector(predicted_z, "predicted_z")
    if measurement.shape != predicted.shape:
        raise ValueError(
            f"z has length {measurement.size} and predicted_z has length {predicted.size}"
        )
    residual = measurement - predicted
    wrapped = []
    if angular_indices:
        if not isinstance(angular_indices, list):
            raise ValueError("angular_indices must be a list of component indexes")
        for index in angular_indices:
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("angular indexes must be integers")
            if index < 0 or index >= residual.size:
                raise ValueError(f"angular index {index} is outside the innovation")
            residual[index] = wrap_angle(float(residual[index]))
            wrapped.append(index)
    return {
        "innovation": to_list(residual),
        "dimension": int(residual.size),
        "wrapped_indices": wrapped,
        "angle_interval": INTERVAL if wrapped else None,
        "note": "Only indexes listed in angular_indices are wrapped. Other components are ordinary differences.",
    }


def innovation_covariance(P_pred, H, R) -> dict:
    covariance, observation, noise = _measurement_matrices(P_pred, H, R)
    raw = observation @ covariance @ observation.T + noise
    matrix, note = _symmetrize_report(raw)
    return {
        "innovation_covariance": to_list(matrix),
        "shape": list(matrix.shape),
        "latex": matrix_latex(matrix),
        "rounding_note": note,
    }


def kalman_gain(P_pred, H, R) -> dict:
    covariance, observation, noise = _measurement_matrices(P_pred, H, R)
    innovation_cov = innovation_covariance(covariance, observation, noise)
    s_matrix = np.asarray(innovation_cov["innovation_covariance"], dtype=float)
    try:
        # Solve S^T K^T = (P H^T)^T, then transpose. S is symmetric after the report step.
        solved = scipy.linalg.solve(s_matrix.T, (covariance @ observation.T).T, assume_a="sym")
    except scipy.linalg.LinAlgError as exc:
        raise ValueError("innovation covariance is singular; the Kalman gain is undefined") from exc
    gain = solved.T
    n, p = gain.shape
    return {
        "kalman_gain": to_list(gain),
        "shape": [n, p],
        "expected_shape": [covariance.shape[0], observation.shape[0]],
        "innovation_covariance": innovation_cov["innovation_covariance"],
        "latex": matrix_latex(gain),
        "rounding_note": innovation_cov["rounding_note"],
    }


def _measurement_matrices(P_pred, H, R):
    covariance = require_square(as_matrix(P_pred, "P_pred"), "P_pred")
    observation = as_matrix(H, "H")
    noise = require_square(as_matrix(R, "R"), "R")
    n = covariance.shape[0]
    if observation.shape[1] != n:
        raise ValueError(f"H has shape {observation.shape}, expected (*, {n})")
    p = observation.shape[0]
    if noise.shape != (p, p):
        raise ValueError(f"R has shape {noise.shape}, expected {(p, p)}")
    return covariance, observation, noise


def ekf_update(x_pred, P_pred, H, R, innovation_vector) -> dict:
    state = as_vector(x_pred, "x_pred")
    covariance, observation, noise = _measurement_matrices(P_pred, H, R)
    if state.size != covariance.shape[0]:
        raise ValueError(
            f"x_pred length {state.size} does not match covariance dimension {covariance.shape[0]}"
        )
    residual = as_vector(innovation_vector, "innovation")
    p = observation.shape[0]
    if residual.size != p:
        raise ValueError(f"innovation length {residual.size} does not match measurement dimension {p}")
    gain_report = kalman_gain(covariance, observation, noise)
    gain = np.asarray(gain_report["kalman_gain"], dtype=float)
    posterior_state = state + gain @ residual
    identity = np.eye(state.size)
    reduction = identity - gain @ observation
    raw = reduction @ covariance @ reduction.T + gain @ noise @ gain.T
    posterior, note = _symmetrize_report(raw)
    return {
        "predicted_state": to_list(state),
        "predicted_covariance": to_list(covariance),
        "innovation": to_list(residual),
        "innovation_covariance": gain_report["innovation_covariance"],
        "kalman_gain": gain_report["kalman_gain"],
        "posterior_state": to_list(posterior_state),
        "posterior_covariance": to_list(posterior),
        "covariance_update": "Joseph form (I-KH) P (I-KH)^T + K R K^T",
        "shapes": {
            "state": [state.size],
            "kalman_gain": list(gain.shape),
            "posterior_covariance": list(posterior.shape),
        },
        "state_latex": matrix_latex(posterior_state.reshape(-1, 1)),
        "gain_latex": matrix_latex(gain),
        "covariance_latex": matrix_latex(posterior),
        "rounding_note": note,
    }


def kalman_predict(x, P, F, Q, B=None, u=None, process_noise_is_state_space=True) -> dict:
    state = as_vector(x, "x")
    transition = as_matrix(F, "F")
    if transition.shape != (state.size, state.size):
        raise ValueError(f"F has shape {transition.shape}, expected {(state.size, state.size)}")
    control_term = np.zeros(state.size)
    control_shape = None
    if B is not None or u is not None:
        if B is None or u is None:
            raise ValueError("B and u must be supplied together")
        control = as_matrix(B, "B")
        command = as_vector(u, "u")
        if control.shape != (state.size, command.size):
            raise ValueError(
                f"B has shape {control.shape}, expected {(state.size, command.size)}"
            )
        control_term = control @ command
        control_shape = list(control.shape)
    predicted_state = transition @ state + control_term
    covariance_report = predict_covariance(
        P,
        F,
        Q,
        B=None if process_noise_is_state_space else B,
        process_noise_is_state_space=process_noise_is_state_space,
    )
    return {
        "predicted_state": to_list(predicted_state),
        "predicted_covariance": covariance_report["predicted_covariance"],
        "state_dimension": int(state.size),
        "control_jacobian_shape": control_shape,
        "process_noise_convention": covariance_report["convention"],
        "covariance_diagnostics": {
            key: covariance_report[key]
            for key in (
                "shape",
                "symmetric",
                "positive_semidefinite",
                "minimum_eigenvalue",
                "eigenvalue_tolerance",
                "note",
                "rounding_note",
            )
            if key in covariance_report
        },
        "state_latex": matrix_latex(predicted_state.reshape(-1, 1)),
        "covariance_latex": matrix_latex(covariance_report["predicted_covariance"]),
    }


def ekf_covariance_predict(P, F, Q, B=None, process_noise_is_state_space=True) -> dict:
    """Covariance prediction using Jacobians already evaluated at the chosen state.

    This does not predict the nonlinear mean. F is the motion Jacobian and B,
    when Q is control noise, is the control Jacobian.
    """

    report = predict_covariance(
        P,
        F,
        Q,
        B=B,
        process_noise_is_state_space=process_noise_is_state_space,
    )
    report["role"] = "EKF covariance prediction. F and B must be Jacobians, not the nonlinear motion function."
    return report


def validate_filter_dimensions(state_dimension, control_dimension, measurement_dimension, matrices=None) -> dict:
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (
        state_dimension, control_dimension, measurement_dimension
    )):
        raise ValueError("state, control, and measurement dimensions must be positive integers")
    n, m, p = state_dimension, control_dimension, measurement_dimension
    expected = {
        "P": (n, n),
        "F": (n, n),
        "B": (n, m),
        "Q_state": (n, n),
        "Q_control": (m, m),
        "H": (p, n),
        "R": (p, p),
        "K": (n, p),
    }
    errors = []
    checked = {}
    for name, matrix in (matrices or {}).items():
        if name not in expected and name not in {"Q"}:
            errors.append(f"unknown matrix role {name}")
            continue
        array = as_matrix(matrix, name)
        if name == "Q":
            continue
        if array.shape != expected[name]:
            errors.append(f"{name} has shape {array.shape}, expected {expected[name]}")
        checked[name] = list(array.shape)
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "state_dimension": n,
        "control_dimension": m,
        "measurement_dimension": p,
        "expected_shapes": {key: list(value) for key, value in expected.items()},
        "checked": checked,
    }
