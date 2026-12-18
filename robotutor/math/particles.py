"""Particle-filter weights, propagation, and resampling.

The spread of the input particles is the prior. Process noise is applied once
during propagation and is not a second copy of that prior. Likelihoods returned
here are measurement likelihoods, not yet normalized importance weights.
Small particle sets are not claimed to represent an arbitrary posterior.
"""

from __future__ import annotations

import numpy as np

from robotutor.math.probability import gaussian_logpdf
from robotutor.math.util import as_vector, to_list

MAX_PARTICLES = 20000
MAX_DIM = 16


def _particles(value) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"particles must have shape (N, dimension), got {array.shape}")
    if array.shape[0] == 0 or array.shape[0] > MAX_PARTICLES or array.shape[1] > MAX_DIM:
        raise ValueError(f"particle set shape {array.shape} exceeds the supported limits")
    if not np.all(np.isfinite(array)):
        raise ValueError("particles must be finite")
    return array


def _normalized_weights(weights) -> np.ndarray:
    array = as_vector(weights, "weights")
    if array.size > MAX_PARTICLES:
        raise ValueError("too many weights")
    if np.any(array < 0):
        raise ValueError("weights must be non-negative")
    total = float(np.sum(array))
    if total <= 0:
        raise ValueError("weights sum to zero")
    normalized = array / total
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"weights must already be normalized (sum is {total:.6g}). "
            "Call normalize_particle_weights first so prior uncertainty is not reapplied implicitly."
        )
    return normalized


def particle_propagation(particles, model, control=None, process_noise_std=None, seed=None) -> dict:
    cloud = _particles(particles)
    if model not in {"static", "xy_velocity", "unicycle"}:
        raise ValueError("model must be static, xy_velocity, or unicycle")
    if model == "xy_velocity" and cloud.shape[1] != 2:
        raise ValueError("xy_velocity particles must have columns x, y")
    if model == "unicycle" and cloud.shape[1] != 3:
        raise ValueError("unicycle particles must have columns x, y, theta")
    control = list(control or [])
    updated = cloud.copy()
    if model == "xy_velocity":
        if len(control) != 3:
            raise ValueError("xy_velocity control is [vx, vy, dt]")
        vx, vy, dt = (float(v) for v in control)
        updated[:, 0] = cloud[:, 0] + vx * dt
        updated[:, 1] = cloud[:, 1] + vy * dt
    elif model == "unicycle":
        if len(control) != 3:
            raise ValueError("unicycle control is [v, omega, dt]")
        speed, omega, dt = (float(v) for v in control)
        heading = cloud[:, 2]
        updated[:, 0] = cloud[:, 0] + speed * np.cos(heading) * dt
        updated[:, 1] = cloud[:, 1] + speed * np.sin(heading) * dt
        updated[:, 2] = cloud[:, 2] + omega * dt
    if process_noise_std is not None:
        noise = np.asarray(process_noise_std, dtype=float).reshape(-1)
        if noise.size == 1:
            noise = np.repeat(noise, cloud.shape[1])
        if noise.shape != (cloud.shape[1],):
            raise ValueError("process_noise_std must be a scalar or one value per state dimension")
        if np.any(noise < 0):
            raise ValueError("process noise standard deviations must be non-negative")
        generator = np.random.default_rng(seed)
        updated = updated + generator.normal(0.0, 1.0, size=updated.shape) * noise
    return {
        "particles": to_list(updated),
        "count": int(updated.shape[0]),
        "dimension": int(updated.shape[1]),
        "model": model,
        "note": (
            "Input particle spread is the prior. Process noise was added once to each propagated particle. "
            "This is not a second copy of the prior covariance."
        ),
    }


def gaussian_particle_likelihood(particles, measurement, variance, component_index=0) -> dict:
    cloud = _particles(particles)
    if isinstance(component_index, bool) or not isinstance(component_index, int):
        raise ValueError("component_index must be an integer")
    if component_index < 0 or component_index >= cloud.shape[1]:
        raise ValueError("component_index is outside the particle state")
    variance_f = float(variance)
    if variance_f <= 0:
        raise ValueError("measurement variance must be positive")
    predicted = cloud[:, component_index]
    logged = gaussian_logpdf(predicted, float(measurement), variance_f)
    log_values = np.asarray(logged["logpdf"], dtype=float)
    return {
        "predicted_components": to_list(predicted),
        "log_likelihood": to_list(log_values),
        "likelihood": to_list(np.exp(log_values)),
        "component_index": component_index,
        "variance": variance_f,
        "note": "These are measurement likelihoods p(z | particle), not normalized importance weights.",
    }


def normalize_particle_weights(weights=None, log_weights=None, prior_weights=None) -> dict:
    if (weights is None) == (log_weights is None):
        raise ValueError("provide exactly one of weights or log_weights")
    if log_weights is not None:
        log_values = as_vector(log_weights, "log_weights")
        finite = log_values[np.isfinite(log_values)]
        if finite.size != log_values.size:
            raise ValueError("log_weights must be finite")
        base = log_values
    else:
        raw = as_vector(weights, "weights")
        if np.any(raw < 0):
            raise ValueError("weights must be non-negative")
        base = np.log(np.maximum(raw, 1e-300))
    if prior_weights is not None:
        prior = as_vector(prior_weights, "prior_weights")
        if prior.shape != base.shape:
            raise ValueError("prior_weights and likelihood weights have different lengths")
        if np.any(prior < 0) or float(np.sum(prior)) <= 0:
            raise ValueError("prior_weights must be non-negative and not all zero")
        base = base + np.log(np.maximum(prior, 1e-300))
        source = "prior_times_likelihood"
    else:
        source = "likelihood_or_weights_only"
    shift = float(np.max(base))
    unnormalized = np.exp(base - shift)
    total = float(np.sum(unnormalized))
    if total <= 0 or not np.isfinite(total):
        raise ValueError("particle weights have a zero or non-finite normalizer")
    normalized = unnormalized / total
    return {
        "normalized_weights": to_list(normalized),
        "normalization_constant_relative": total,
        "max_log_weight": shift,
        "effective_sample_size": float(1.0 / np.sum(normalized**2)),
        "source": source,
    }


def effective_sample_size(weights) -> dict:
    normalized = _normalized_weights(weights)
    ess = float(1.0 / np.sum(normalized**2))
    return {
        "effective_sample_size": ess,
        "particle_count": int(normalized.size),
        "fraction": ess / normalized.size,
        "note": "ESS uses normalized weights. It is not a claim that this particle count is sufficient.",
    }


def _resample(weights, kind: str, seed=None, particles=None) -> dict:
    normalized = _normalized_weights(weights)
    count = normalized.size
    generator = np.random.default_rng(seed)
    if kind == "multinomial":
        indices = generator.choice(count, size=count, replace=True, p=normalized)
    else:
        if kind == "systematic":
            positions = (np.arange(count) + generator.random()) / count
        elif kind == "stratified":
            positions = (np.arange(count) + generator.random(count)) / count
        else:
            raise ValueError("unknown resampling method")
        cumulative = np.cumsum(normalized)
        cumulative[-1] = 1.0
        indices = np.searchsorted(cumulative, positions, side="left")
        indices = np.clip(indices, 0, count - 1)
    result = {
        "method": kind,
        "indices": [int(v) for v in indices],
        "resampled_weights": to_list(np.full(count, 1.0 / count)),
        "seed": seed,
        "note": "After resampling, weights are uniform. Do not multiply by the pre-resampling weights again.",
    }
    if particles is not None:
        cloud = _particles(particles)
        if cloud.shape[0] != count:
            raise ValueError("particles and weights have different counts")
        result["particles"] = to_list(cloud[indices])
    return result


def multinomial_resampling(weights, seed=None, particles=None) -> dict:
    return _resample(weights, "multinomial", seed, particles)


def systematic_resampling(weights, seed=None, particles=None) -> dict:
    return _resample(weights, "systematic", seed, particles)


def stratified_resampling(weights, seed=None, particles=None) -> dict:
    return _resample(weights, "stratified", seed, particles)
