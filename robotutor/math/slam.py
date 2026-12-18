"""Bearing and range measurement models with explicit state layouts.

Landmark indexes are zero-based. A landmark named "landmark 1" in prose is
index 0 here.

Layouts:
- xy_fixed_heading: state is [x, y, l1x, l1y, ...]. Heading is a known scalar.
- xytheta: state is [x, y, theta, l1x, l1y, ...]. Heading is estimated.

Zeros in H mean the measurement does not depend directly on that state
component. They do not imply a zero Kalman-gain row when cross-covariance
is present.
"""

from __future__ import annotations

import math

import numpy as np

from robotutor.math.angles import INTERVAL, wrap_angle
from robotutor.math.util import as_vector, matrix_latex, to_list


class SlamModelError(ValueError):
    pass


def _parse(state, layout: str, landmark_index: int) -> dict:
    vector = as_vector(state, "state")
    if layout == "xy_fixed_heading":
        pose = 2
        heading_index = None
    elif layout == "xytheta":
        pose = 3
        heading_index = 2
    else:
        raise SlamModelError(
            "layout must be 'xy_fixed_heading' or 'xytheta'. "
            "The layout is never inferred from the vector length."
        )
    if vector.size < pose + 2 or (vector.size - pose) % 2 != 0:
        raise SlamModelError(
            f"state length {vector.size} does not match layout {layout}. "
            "Landmarks occupy two coordinates each after the pose."
        )
    n_landmarks = (vector.size - pose) // 2
    if isinstance(landmark_index, bool) or not isinstance(landmark_index, int):
        raise SlamModelError("landmark_index must be a zero-based integer")
    if landmark_index < 0 or landmark_index >= n_landmarks:
        raise SlamModelError(
            f"landmark_index {landmark_index} is outside 0..{n_landmarks - 1}. Indexes are zero-based."
        )
    base = pose + 2 * landmark_index
    return {
        "state": vector,
        "n": int(vector.size),
        "pose": pose,
        "heading_index": heading_index,
        "landmark_index": landmark_index,
        "landmark_base": base,
        "n_landmarks": n_landmarks,
        "layout": layout,
    }


def _geometry(info: dict) -> tuple[float, float, float, float]:
    rx = float(info["state"][0])
    ry = float(info["state"][1])
    lx = float(info["state"][info["landmark_base"]])
    ly = float(info["state"][info["landmark_base"] + 1])
    dx = lx - rx
    dy = ly - ry
    radius_sq = dx * dx + dy * dy
    if radius_sq <= 1e-18:
        raise SlamModelError(
            "The robot and landmark are at the same position, so range and bearing Jacobians are undefined."
        )
    return dx, dy, math.sqrt(radius_sq), radius_sq


def _heading_value(info: dict, heading):
    if info["heading_index"] is None:
        if heading is None:
            raise SlamModelError("xy_fixed_heading requires heading in radians")
        value = float(heading)
        if not math.isfinite(value):
            raise SlamModelError("heading must be finite")
        return value
    return float(info["state"][info["heading_index"]])


def sifting_matrix(state_dimension: int, indices: list[int]) -> dict:
    if isinstance(state_dimension, bool) or not isinstance(state_dimension, int) or state_dimension <= 0:
        raise SlamModelError("state_dimension must be a positive integer")
    if not isinstance(indices, list) or not indices:
        raise SlamModelError("indices must be a non-empty list")
    if state_dimension > 64 or len(indices) > 64:
        raise SlamModelError("sifting matrix is limited to dimension 64")
    matrix = np.zeros((len(indices), state_dimension))
    for row, index in enumerate(indices):
        if isinstance(index, bool) or not isinstance(index, int):
            raise SlamModelError("indices must be integers")
        if index < 0 or index >= state_dimension:
            raise SlamModelError(f"index {index} is outside the state")
        matrix[row, index] = 1.0
    return {
        "sifting_matrix": to_list(matrix),
        "shape": list(matrix.shape),
        "convention": "S has shape (len(indices), state_dimension) and S @ state selects those components.",
        "indices": list(indices),
        "latex": matrix_latex(matrix),
    }


def _local_indices(info: dict, include_heading: bool) -> list[int]:
    indices = [0, 1]
    if include_heading and info["heading_index"] is not None:
        indices.append(info["heading_index"])
    indices.extend([info["landmark_base"], info["landmark_base"] + 1])
    return indices


def _pack(info, full, include_heading: bool, units: str, predicted, extra=None) -> dict:
    indices = _local_indices(info, include_heading=include_heading)
    local = full[:, indices]
    sifting = sifting_matrix(info["n"], indices)
    result = {
        "predicted_observation": predicted,
        "units": units,
        "layout": info["layout"],
        "landmark_index_zero_based": info["landmark_index"],
        "state_dimension": info["n"],
        "full_jacobian": to_list(full),
        "full_jacobian_shape": list(full.shape),
        "local_jacobian": to_list(local),
        "local_jacobian_shape": list(local.shape),
        "local_indices": indices,
        "sifting_matrix": sifting["sifting_matrix"],
        "sifting_shape": sifting["shape"],
        "jacobian_latex": matrix_latex(full),
        "note": (
            "A zero column in H says this measurement does not depend on that state component. "
            "The Kalman gain can still update it through cross-covariance."
        ),
    }
    if extra:
        result.update(extra)
    return result


def bearing_measurement(state, landmark_index, layout, heading=None) -> dict:
    info = _parse(state, layout, landmark_index)
    dx, dy, radius, _ = _geometry(info)
    theta = _heading_value(info, heading)
    predicted = float(wrap_angle(math.atan2(dy, dx) - theta))
    return {
        "predicted_observation": [predicted],
        "units": "radians",
        "angle_interval": INTERVAL,
        "range": radius,
        "layout": layout,
        "landmark_index_zero_based": landmark_index,
        "state_dimension": info["n"],
        "heading_source": "state" if info["heading_index"] is not None else "argument",
    }


def bearing_jacobian(state, landmark_index, layout, heading=None) -> dict:
    info = _parse(state, layout, landmark_index)
    dx, dy, radius, radius_sq = _geometry(info)
    _heading_value(info, heading)
    full = np.zeros((1, info["n"]))
    full[0, 0] = dy / radius_sq
    full[0, 1] = -dx / radius_sq
    full[0, info["landmark_base"]] = -dy / radius_sq
    full[0, info["landmark_base"] + 1] = dx / radius_sq
    if info["heading_index"] is not None:
        full[0, info["heading_index"]] = -1.0
    predicted = bearing_measurement(state, landmark_index, layout, heading)
    return _pack(
        info,
        full,
        include_heading=True,
        units="radians",
        predicted=predicted["predicted_observation"],
        extra={"range": radius, "measurement": "bearing"},
    )


def range_measurement(state, landmark_index, layout, heading=None) -> dict:
    info = _parse(state, layout, landmark_index)
    _dx, _dy, radius, _ = _geometry(info)
    return {
        "predicted_observation": [radius],
        "units": "same units as the coordinates",
        "layout": layout,
        "landmark_index_zero_based": landmark_index,
        "state_dimension": info["n"],
    }


def range_jacobian(state, landmark_index, layout, heading=None) -> dict:
    info = _parse(state, layout, landmark_index)
    dx, dy, radius, _ = _geometry(info)
    full = np.zeros((1, info["n"]))
    full[0, 0] = -dx / radius
    full[0, 1] = -dy / radius
    full[0, info["landmark_base"]] = dx / radius
    full[0, info["landmark_base"] + 1] = dy / radius
    predicted = range_measurement(state, landmark_index, layout, heading)
    return _pack(
        info,
        full,
        include_heading=False,
        units="same units as the coordinates",
        predicted=predicted["predicted_observation"],
        extra={"measurement": "range"},
    )


def range_bearing_measurement(state, landmark_index, layout, heading=None) -> dict:
    distance = range_measurement(state, landmark_index, layout, heading)
    angle = bearing_measurement(state, landmark_index, layout, heading)
    return {
        "predicted_observation": [distance["predicted_observation"][0], angle["predicted_observation"][0]],
        "units": ["coordinate units", "radians"],
        "layout": layout,
        "landmark_index_zero_based": landmark_index,
        "state_dimension": distance["state_dimension"],
        "order": ["range", "bearing"],
    }


def range_bearing_jacobian(state, landmark_index, layout, heading=None) -> dict:
    info = _parse(state, layout, landmark_index)
    range_part = range_jacobian(state, landmark_index, layout, heading)
    bearing_part = bearing_jacobian(state, landmark_index, layout, heading)
    full = np.vstack([
        np.asarray(range_part["full_jacobian"], dtype=float),
        np.asarray(bearing_part["full_jacobian"], dtype=float),
    ])
    predicted = range_bearing_measurement(state, landmark_index, layout, heading)
    return _pack(
        info,
        full,
        include_heading=True,
        units="range then bearing (radians)",
        predicted=predicted["predicted_observation"],
        extra={"measurement": "range_bearing", "order": ["range", "bearing"]},
    )


def _resolve_landmark_index(info_n_landmarks: int, landmark_index, landmark_number):
    converted = None
    if landmark_number is not None:
        if isinstance(landmark_number, bool) or not isinstance(landmark_number, int) or landmark_number < 1:
            raise SlamModelError("landmark_number is the one-based label from the problem and must be an integer >= 1")
        converted = landmark_number - 1
    if landmark_index is not None and isinstance(landmark_index, bool):
        raise SlamModelError("landmark_index must be a zero-based integer")
    if landmark_index is not None and converted is not None and int(landmark_index) != converted:
        raise SlamModelError(
            f"landmark_index {landmark_index} is zero-based and does not match "
            f"landmark_number {landmark_number}, which is index {converted}"
        )
    if landmark_index is None and converted is None:
        raise SlamModelError("Provide landmark_index (zero-based) or landmark_number (one-based prose label)")
    return int(landmark_index) if landmark_index is not None else converted


def _assemble_state(layout: str, state, robot_position, landmark_positions):
    if state is not None:
        return state
    if robot_position is None or not landmark_positions:
        raise SlamModelError("Provide state, or robot_position together with landmark_positions")
    robot = as_vector(robot_position, "robot_position")
    expected = 2 if layout == "xy_fixed_heading" else 3 if layout == "xytheta" else None
    if expected is None:
        raise SlamModelError("layout must be 'xy_fixed_heading' or 'xytheta'")
    if robot.size != expected:
        raise SlamModelError(f"robot_position length {robot.size} does not match layout {layout}")
    flat = [float(value) for value in robot]
    for index, landmark in enumerate(landmark_positions):
        coords = as_vector(landmark, f"landmark_positions[{index}]")
        if coords.size != 2:
            raise SlamModelError(f"landmark {index + 1} must have two coordinates")
        flat.extend(float(value) for value in coords)
    return flat


def _measurement_noise(R, measurement_variance):
    if R is not None and measurement_variance is not None:
        raise SlamModelError("Provide R or measurement_variance, not both")
    if measurement_variance is not None:
        variance = float(measurement_variance)
        if not math.isfinite(variance) or variance <= 0:
            raise SlamModelError("measurement_variance must be a positive finite number")
        return [[variance]]
    if R is None:
        raise SlamModelError("Provide R or measurement_variance")
    return R


def _predicted_covariance(P_pred, covariance_scale, dimension: int):
    if P_pred is not None and covariance_scale is not None:
        raise SlamModelError("Provide P_pred or covariance_scale, not both")
    if covariance_scale is not None:
        scale = float(covariance_scale)
        if not math.isfinite(scale) or scale < 0:
            raise SlamModelError("covariance_scale must be finite and non-negative")
        return (scale * np.eye(dimension)).tolist()
    if P_pred is None:
        raise SlamModelError("Provide P_pred or covariance_scale")
    return P_pred


def bearing_only_ekf_update(
    layout,
    measured_bearing,
    landmark_index=None,
    landmark_number=None,
    state=None,
    robot_position=None,
    landmark_positions=None,
    heading=None,
    P_pred=None,
    covariance_scale=None,
    R=None,
    measurement_variance=None,
) -> dict:
    """One bearing-only EKF measurement update with every intermediate matrix.

    The physical model is an input. This function does not decide whether a
    bearing-only update is the right model. Landmark prose labels are one-based;
    landmark_index is zero-based.
    """

    from robotutor.math.kalman import ekf_update, innovation

    assembled = _assemble_state(layout, state, robot_position, landmark_positions)
    probe = as_vector(assembled, "state")
    pose = 2 if layout == "xy_fixed_heading" else 3 if layout == "xytheta" else None
    if pose is None:
        raise SlamModelError("layout must be 'xy_fixed_heading' or 'xytheta'")
    n_landmarks = (probe.size - pose) // 2 if probe.size >= pose else -1
    chosen = _resolve_landmark_index(n_landmarks, landmark_index, landmark_number)
    geometry = bearing_jacobian(assembled, chosen, layout, heading)
    predicted = float(geometry["predicted_observation"][0])
    measurement = float(measured_bearing)
    if not math.isfinite(measurement):
        raise SlamModelError("measured_bearing must be finite")
    residual = innovation([measurement], [predicted], angular_indices=[0])
    covariance = _predicted_covariance(P_pred, covariance_scale, geometry["state_dimension"])
    noise = _measurement_noise(R, measurement_variance)
    updated = ekf_update(
        assembled,
        covariance,
        geometry["full_jacobian"],
        noise,
        residual["innovation"],
    )
    return {
        "steps": [
            "validate_state_layout_and_landmark",
            "predicted_bearing_and_measurement_jacobian",
            "wrapped_bearing_innovation",
            "innovation_covariance",
            "kalman_gain",
            "posterior_state",
            "joseph_posterior_covariance",
        ],
        "deliverables": [
            "predicted_bearing",
            "measurement_jacobian",
            "innovation",
            "innovation_covariance",
            "kalman_gain",
            "posterior_state",
            "posterior_covariance",
        ],
        "state": updated["predicted_state"],
        "state_dimension": geometry["state_dimension"],
        "layout": layout,
        "heading_radians": None if geometry["layout"] == "xytheta" else float(heading),
        "landmark_index_zero_based": chosen,
        "landmark_number_one_based": chosen + 1,
        "predicted_bearing": predicted,
        "predicted_bearing_units": "radians",
        "measurement_jacobian": geometry["full_jacobian"],
        "measurement_jacobian_shape": geometry["full_jacobian_shape"],
        "jacobian_latex": geometry["jacobian_latex"],
        "innovation": residual["innovation"],
        "innovation_wrapped": True,
        "angle_interval": INTERVAL,
        "innovation_covariance": updated["innovation_covariance"],
        "kalman_gain": updated["kalman_gain"],
        "posterior_state": updated["posterior_state"],
        "posterior_covariance": updated["posterior_covariance"],
        "covariance_update": updated["covariance_update"],
        "shapes": updated["shapes"],
        "measurement_variance_role": "R is the bearing variance, not a log-density",
        "note": (
            "These values were computed by the deterministic engine. "
            "A zero column of H does not by itself make the matching Kalman-gain row zero. "
            "This result does not prove that the bearing-only model was the appropriate one."
        ),
    }


def landmark_measurement_prediction(state, landmark_index, layout, model, heading=None) -> dict:
    if model == "bearing":
        return bearing_jacobian(state, landmark_index, layout, heading)
    if model == "range":
        return range_jacobian(state, landmark_index, layout, heading)
    if model == "range_bearing":
        return range_bearing_jacobian(state, landmark_index, layout, heading)
    raise SlamModelError("model must be bearing, range, or range_bearing")


def finite_difference_jacobian(function, state, eps: float = 1e-6) -> np.ndarray:
    point = as_vector(state, "state")
    if eps <= 0:
        raise ValueError("eps must be positive")
    base_up = None
    columns = []
    for index in range(point.size):
        step = np.zeros(point.size)
        step[index] = eps
        plus = np.atleast_1d(np.asarray(function(point + step), dtype=float))
        minus = np.atleast_1d(np.asarray(function(point - step), dtype=float))
        if base_up is None:
            base_up = plus.size
        columns.append((plus - minus) / (2.0 * eps))
    return np.column_stack(columns)
