"""Covariance construction and linear uncertainty propagation.

Cov(x, y) = rho * sigma_x * sigma_y. Diagonal covariance entries are variances,
which are squared standard deviations. Invalid matrices are reported and are
not repaired.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

from robotutor.math.util import as_matrix, as_vector, matrix_latex, require_square, symmetry_error, to_list

EIGENVALUE_TOLERANCE = 1e-9
SYMMETRY_TOLERANCE = 1e-8


def _diagnostics(matrix: np.ndarray, tolerance: float = EIGENVALUE_TOLERANCE) -> dict:
    gap = symmetry_error(matrix)
    variances = np.diag(matrix).astype(float)
    report = {
        "shape": list(matrix.shape),
        "symmetry_error": gap,
        "symmetric": gap <= SYMMETRY_TOLERANCE,
        "diagonal_variances": variances.tolist(),
        "standard_deviations": None,
        "eigenvalues": None,
        "minimum_eigenvalue": None,
        "positive_semidefinite": None,
        "eigenvalue_tolerance": tolerance,
        "note": None,
        "latex": matrix_latex(matrix),
    }
    if np.any(variances < -tolerance):
        report["note"] = "negative diagonal entries are variances and are invalid"
        report["positive_semidefinite"] = False
    elif np.all(variances >= -tolerance):
        safe = np.clip(variances, 0.0, None)
        report["standard_deviations"] = np.sqrt(safe).tolist()
    if gap > SYMMETRY_TOLERANCE:
        report["positive_semidefinite"] = False
        report["note"] = (
            "matrix is not symmetric, so it was not declared positive semidefinite "
            f"(max asymmetry {gap:.3e})"
        )
        return report
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues = scipy.linalg.eigvalsh(symmetric)
    minimum = float(np.min(eigenvalues))
    report["eigenvalues"] = [float(value) for value in eigenvalues]
    report["minimum_eigenvalue"] = minimum
    if minimum >= -tolerance:
        report["positive_semidefinite"] = True
        if minimum < 0:
            report["note"] = (
                f"minimum eigenvalue {minimum:.3e} is negative but within tolerance {tolerance:.0e}; "
                "the matrix was not modified"
            )
    else:
        report["positive_semidefinite"] = False
        report["note"] = (
            f"minimum eigenvalue {minimum:.3e} is below tolerance {tolerance:.0e}; matrix was not repaired"
        )
    return report


def check_covariance(covariance) -> dict:
    matrix = require_square(as_matrix(covariance, "covariance"), "covariance")
    return {"covariance": to_list(matrix), **_diagnostics(matrix)}


def covariance_from_correlations(standard_deviations, correlation_matrix) -> dict:
    sigmas = as_vector(standard_deviations, "standard_deviations")
    corr = require_square(as_matrix(correlation_matrix, "correlation_matrix"), "correlation_matrix")
    if corr.shape[0] != sigmas.size:
        raise ValueError(
            f"correlation matrix shape {corr.shape} does not match {sigmas.size} standard deviations"
        )
    if np.any(sigmas < 0):
        raise ValueError("standard deviations must be non-negative")
    if symmetry_error(corr) > SYMMETRY_TOLERANCE:
        raise ValueError("correlation matrix must be symmetric")
    if np.any(np.abs(corr) > 1.0 + 1e-8):
        raise ValueError("correlation entries must lie in [-1, 1]")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-6):
        raise ValueError("the diagonal of a correlation matrix must be 1")
    covariance = corr * np.outer(sigmas, sigmas)
    contributions = []
    for i in range(sigmas.size):
        for j in range(sigmas.size):
            contributions.append(
                {
                    "row": i,
                    "column": j,
                    "correlation": float(corr[i, j]),
                    "sigma_i": float(sigmas[i]),
                    "sigma_j": float(sigmas[j]),
                    "covariance": float(covariance[i, j]),
                    "formula": "rho_ij * sigma_i * sigma_j",
                }
            )
    return {
        "standard_deviations": to_list(sigmas),
        "correlation_matrix": to_list(corr),
        "covariance": to_list(covariance),
        "contributions": contributions,
        **_diagnostics(covariance),
    }


def covariance_to_correlation(covariance) -> dict:
    matrix = require_square(as_matrix(covariance, "covariance"), "covariance")
    if symmetry_error(matrix) > SYMMETRY_TOLERANCE:
        raise ValueError("covariance must be symmetric before converting to a correlation matrix")
    variances = np.diag(matrix)
    if np.any(variances < -EIGENVALUE_TOLERANCE):
        raise ValueError("covariance has a negative variance")
    sigmas = np.sqrt(np.clip(variances, 0.0, None))
    corr = np.eye(matrix.shape[0])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[0]):
            if i == j:
                continue
            if sigmas[i] == 0 or sigmas[j] == 0:
                if abs(matrix[i, j]) > EIGENVALUE_TOLERANCE:
                    raise ValueError(
                        f"covariance entry {(i, j)} is nonzero while a standard deviation is zero"
                    )
                corr[i, j] = 0.0
            else:
                corr[i, j] = matrix[i, j] / (sigmas[i] * sigmas[j])
    return {
        "covariance": to_list(matrix),
        "standard_deviations": sigmas.tolist(),
        "correlation_matrix": to_list(corr),
        **_diagnostics(matrix),
    }


def predict_covariance(P, F, Q, B=None, process_noise_is_state_space=True) -> dict:
    """Propagate covariance.

    If process_noise_is_state_space is true, Q is already in state space and
    P' = F P F^T + Q.
    If it is false, Q is control-space noise and B is required:
    P' = F P F^T + B Q B^T.
    """

    prior = require_square(as_matrix(P, "P"), "P")
    transition = as_matrix(F, "F")
    noise = as_matrix(Q, "Q")
    n = prior.shape[0]
    if transition.shape != (n, n):
        raise ValueError(f"F has shape {transition.shape}, expected {(n, n)}")
    control = None
    if process_noise_is_state_space:
        if noise.shape != (n, n):
            raise ValueError(
                f"state-space Q has shape {noise.shape}, expected {(n, n)}. "
                "Pass process_noise_is_state_space=false when Q is control noise."
            )
        predicted = transition @ prior @ transition.T + noise
        convention = "state_space_Q"
    else:
        if B is None:
            raise ValueError("control-space Q requires B")
        control = as_matrix(B, "B")
        if control.shape[0] != n:
            raise ValueError(f"B has {control.shape[0]} rows, expected {n}")
        m = control.shape[1]
        if noise.shape != (m, m):
            raise ValueError(f"control-space Q has shape {noise.shape}, expected {(m, m)}")
        predicted = transition @ prior @ transition.T + control @ noise @ control.T
        convention = "control_space_Q"
    gap = symmetry_error(predicted)
    if 0 < gap <= 1e-8:
        predicted = 0.5 * (predicted + predicted.T)
        rounding_note = f"symmetrized propagation roundoff; max asymmetry was {gap:.3e}"
    else:
        rounding_note = None
    return {
        "predicted_covariance": to_list(predicted),
        "convention": convention,
        "rounding_note": rounding_note,
        **_diagnostics(predicted),
    }


def block_diagonal_covariance(blocks) -> dict:
    if not isinstance(blocks, (list, tuple)) or not blocks:
        raise ValueError("blocks must be a non-empty list of square matrices")
    matrices = []
    for index, block in enumerate(blocks):
        matrix = require_square(as_matrix(block, f"block[{index}]"), f"block[{index}]")
        matrices.append(matrix)
    result = scipy.linalg.block_diag(*matrices)
    return {"covariance": to_list(result), "block_shapes": [list(m.shape) for m in matrices], **_diagnostics(result)}


def state_covariance_augmentation(covariance, new_covariance, cross_covariance=None) -> dict:
    prior = require_square(as_matrix(covariance, "covariance"), "covariance")
    added = require_square(as_matrix(new_covariance, "new_covariance"), "new_covariance")
    n = prior.shape[0]
    m = added.shape[0]
    if cross_covariance is None:
        cross = np.zeros((n, m))
    else:
        cross = as_matrix(cross_covariance, "cross_covariance")
        if cross.shape != (n, m):
            raise ValueError(f"cross_covariance has shape {cross.shape}, expected {(n, m)}")
    augmented = np.block([[prior, cross], [cross.T, added]])
    return {
        "covariance": to_list(augmented),
        "previous_dimension": n,
        "added_dimension": m,
        "state_dimension": n + m,
        **_diagnostics(augmented),
    }
