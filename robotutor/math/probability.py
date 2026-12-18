"""Discrete and Gaussian probability tools.

Returned dictionaries include intermediate quantities so a language model can
explain them instead of recomputing them.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg
from scipy.special import logsumexp

from robotutor.math.util import as_matrix, as_vector, require_square, to_list


def _nonnegative_vector(value, name: str) -> np.ndarray:
    array = as_vector(value, name)
    if np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    return array


def normalize_probabilities(weights) -> dict:
    array = _nonnegative_vector(weights, "weights")
    total = float(np.sum(array))
    if total <= 0:
        raise ValueError("weights sum to zero, so they cannot be normalized")
    posterior = array / total
    return {
        "weights": to_list(array),
        "normalization_constant": total,
        "normalized": to_list(posterior),
    }


def bayes_update(prior, likelihood) -> dict:
    prior_v = _nonnegative_vector(prior, "prior")
    like_v = _nonnegative_vector(likelihood, "likelihood")
    if prior_v.shape != like_v.shape:
        raise ValueError(
            f"prior length {prior_v.size} does not match likelihood length {like_v.size}"
        )
    unnormalized = prior_v * like_v
    total = float(np.sum(unnormalized))
    if total <= 0:
        raise ValueError("Bayesian update has a zero normalizing constant")
    posterior = unnormalized / total
    return {
        "prior": to_list(prior_v),
        "likelihood": to_list(like_v),
        "unnormalized_posterior": to_list(unnormalized),
        "normalization_constant": total,
        "posterior": to_list(posterior),
    }


def conditional_probability(event_and_condition, condition) -> dict:
    joint = float(event_and_condition)
    given = float(condition)
    if not math.isfinite(joint) or not math.isfinite(given):
        raise ValueError("probabilities must be finite")
    if joint < 0 or given < 0:
        raise ValueError("probabilities must be non-negative")
    if given == 0:
        raise ValueError("condition probability is zero")
    if joint - given > 1e-9:
        raise ValueError("P(event and condition) cannot exceed P(condition)")
    return {
        "event_and_condition": joint,
        "condition": given,
        "conditional_probability": joint / given,
    }


def gaussian_logpdf(x, mean, variance) -> dict:
    variance_f = float(variance)
    mean_f = float(mean)
    if not math.isfinite(variance_f) or not math.isfinite(mean_f):
        raise ValueError("mean and variance must be finite")
    if variance_f <= 0:
        raise ValueError("variance must be positive")
    values = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("x must be finite")
    log_norm = -0.5 * (math.log(2.0 * math.pi * variance_f))
    quad = -0.5 * (values - mean_f) ** 2 / variance_f
    log_pdf = log_norm + quad
    return {
        "x": values.tolist() if values.ndim else float(values),
        "mean": mean_f,
        "variance": variance_f,
        "logpdf": log_pdf.tolist() if isinstance(log_pdf, np.ndarray) and log_pdf.ndim else float(log_pdf),
    }


def gaussian_pdf(x, mean, variance) -> dict:
    logged = gaussian_logpdf(x, mean, variance)
    log_pdf = np.asarray(logged["logpdf"], dtype=float)
    pdf = np.exp(log_pdf)
    logged["pdf"] = pdf.tolist() if pdf.ndim else float(pdf)
    return logged


def multivariate_gaussian_logpdf(x, mean, covariance) -> dict:
    point = as_vector(x, "x")
    center = as_vector(mean, "mean")
    cov = require_square(as_matrix(covariance, "covariance"), "covariance")
    if point.shape != center.shape:
        raise ValueError("x and mean have different lengths")
    if cov.shape[0] != point.size:
        raise ValueError(
            f"covariance shape {cov.shape} does not match state dimension {point.size}"
        )
    if symmetry_gap(cov) > 1e-7:
        raise ValueError(
            f"covariance is not symmetric (max |C-C^T| = {symmetry_gap(cov):.3e})"
        )
    try:
        factor = scipy.linalg.cho_factor(cov, lower=True, check_finite=True)
    except scipy.linalg.LinAlgError as exc:
        raise ValueError(
            "covariance must be positive definite for a Gaussian density"
        ) from exc
    diff = point - center
    solved = scipy.linalg.cho_solve(factor, diff, check_finite=True)
    quad = float(diff @ solved)
    logdet = float(2.0 * np.sum(np.log(np.diag(factor[0]))))
    dimension = point.size
    log_pdf = -0.5 * (dimension * math.log(2.0 * math.pi) + logdet + quad)
    return {
        "dimension": dimension,
        "logpdf": log_pdf,
        "mahalanobis_squared": quad,
        "log_determinant": logdet,
    }


def symmetry_gap(array: np.ndarray) -> float:
    return float(np.max(np.abs(array - array.T)))


def normalize_log_weights(log_weights) -> dict:
    values = as_vector(log_weights, "log_weights")
    normalizer = float(logsumexp(values))
    if not math.isfinite(normalizer):
        raise ValueError("log-weights have no finite normalizer")
    normalized = np.exp(values - normalizer)
    return {
        "log_weights": to_list(values),
        "log_normalizer": normalizer,
        "normalized": to_list(normalized),
    }


def occupancy_log_odds_update(log_odds, measurement_log_odds, prior_log_odds=0.0) -> dict:
    """Binary occupancy update l <- l + l(z) - l0.

    measurement_log_odds is the inverse-sensor log-odds, not a probability.
    This function does not clamp the result.
    """

    current = float(log_odds)
    measured = float(measurement_log_odds)
    prior = float(prior_log_odds)
    for name, value in (("log_odds", current), ("measurement_log_odds", measured), ("prior_log_odds", prior)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    updated = current + measured - prior

    def _prob(log_odd: float) -> float:
        if log_odd >= 0:
            return 1.0 / (1.0 + math.exp(-log_odd))
        exp_value = math.exp(log_odd)
        return exp_value / (1.0 + exp_value)

    return {
        "log_odds": current,
        "measurement_log_odds": measured,
        "prior_log_odds": prior,
        "updated_log_odds": updated,
        "updated_probability": _prob(updated),
        "convention": "l_new = l + inverse_sensor_log_odds - prior_log_odds",
    }
