"""Stable import path for the deterministic engine and the tool registry."""

from robotutor.math.angles import wrap_angle
from robotutor.math.covariance import (
    block_diagonal_covariance,
    check_covariance,
    covariance_from_correlations,
    covariance_to_correlation,
    predict_covariance,
    state_covariance_augmentation,
)
from robotutor.math.kalman import (
    ekf_covariance_predict,
    ekf_update,
    innovation,
    innovation_covariance,
    kalman_gain,
    kalman_predict,
    validate_filter_dimensions,
)
from robotutor.math.mdp import (
    bellman_action_values,
    bellman_backup,
    bounded_transition_row,
    extract_greedy_policy,
    policy_evaluation,
    value_iteration,
)
from robotutor.math.particles import (
    effective_sample_size,
    gaussian_particle_likelihood,
    multinomial_resampling,
    normalize_particle_weights,
    particle_propagation,
    stratified_resampling,
    systematic_resampling,
)
from robotutor.math.probability import (
    bayes_update,
    conditional_probability,
    gaussian_logpdf,
    gaussian_pdf,
    multivariate_gaussian_logpdf,
    normalize_log_weights,
    normalize_probabilities,
    occupancy_log_odds_update,
)
from robotutor.math.registry import REGISTRY, ToolNotAllowed, ToolRun, execute, list_tools, openai_tool_specs
from robotutor.math.slam import (
    bearing_jacobian,
    bearing_measurement,
    finite_difference_jacobian,
    landmark_measurement_prediction,
    range_bearing_jacobian,
    range_bearing_measurement,
    range_jacobian,
    range_measurement,
    sifting_matrix,
)
from robotutor.math.symbolic import differentiate, motion_model

__all__ = [name for name in globals() if not name.startswith("_")]
