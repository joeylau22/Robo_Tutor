"""Array conversion and diagnostics shared by the math tools."""

from __future__ import annotations

import numpy as np


def as_vector(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 2 and 1 in array.shape:
        array = array.reshape(-1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def as_matrix(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D matrix, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def require_square(array: np.ndarray, name: str) -> np.ndarray:
    if array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square, got shape {array.shape}")
    return array


def require_shape(array: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    return array


def symmetry_error(array: np.ndarray) -> float:
    return float(np.max(np.abs(array - array.T)))


def to_list(array) -> list:
    return np.asarray(array, dtype=float).tolist()


def matrix_latex(array) -> str:
    matrix = np.atleast_2d(np.asarray(array, dtype=float))
    rows = []
    for row in matrix:
        cells = []
        for value in row:
            number = float(value)
            if abs(number - round(number)) < 1e-10:
                cells.append(str(int(round(number))))
            else:
                cells.append(f"{number:.6g}")
        rows.append(" & ".join(cells))
    return r"\begin{bmatrix}" + r"\\".join(rows) + r"\end{bmatrix}"
