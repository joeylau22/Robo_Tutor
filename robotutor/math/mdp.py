"""Finite Markov decision processes.

Default convention, named "standard":
    Q(s, a) = r(s, a) + gamma * sum_{s'} P(s' | s, a) V(s')

Alternative, named "discount_reward_and_successor":
    Q(s, a) = gamma * (r(s, a) + sum_{s'} P(s' | s, a) V(s'))

The alternative is used only when selected. Lecture notes that discount the
movement cost and the successor together need that explicit option.
"""

from __future__ import annotations

import numpy as np

from robotutor.math.util import as_matrix, as_vector, to_list

CONVENTIONS = ("standard", "discount_reward_and_successor")


def _transition(transitions) -> np.ndarray:
    array = np.asarray(transitions, dtype=float)
    if array.ndim != 3 or array.shape[0] != array.shape[2]:
        raise ValueError("transitions must have shape (states, actions, next_states)")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("transitions are empty")
    if array.shape[0] > 400 or array.shape[1] > 20:
        raise ValueError("MDP exceeds the supported size")
    if not np.all(np.isfinite(array)) or np.any(array < -1e-12):
        raise ValueError("transition probabilities must be finite and non-negative")
    return array


def _rewards(rewards, n_states: int, n_actions: int) -> np.ndarray:
    array = np.asarray(rewards, dtype=float)
    if array.shape != (n_states, n_actions):
        raise ValueError(f"rewards have shape {array.shape}, expected {(n_states, n_actions)}")
    if not np.all(np.isfinite(array)):
        raise ValueError("rewards must be finite")
    return array


def _check_probabilities(transitions: np.ndarray, terminals: set[int]) -> None:
    sums = transitions.sum(axis=2)
    for state in range(transitions.shape[0]):
        for action in range(transitions.shape[1]):
            total = float(sums[state, action])
            if state in terminals:
                if total > 1e-8 and abs(total - 1.0) > 1e-6:
                    raise ValueError(f"terminal state {state} has an invalid transition row")
                continue
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"transitions from state {state} action {action} sum to {total:.6g}, not 1"
                )


def _gamma(gamma: float) -> float:
    value = float(gamma)
    if not np.isfinite(value) or value < 0 or value > 1:
        raise ValueError("gamma must be in [0, 1]")
    return value


def bellman_action_values(values, transitions, rewards, gamma, reward_convention="standard", terminals=None) -> dict:
    if reward_convention not in CONVENTIONS:
        raise ValueError(f"reward_convention must be one of {CONVENTIONS}")
    discount = _gamma(gamma)
    tensor = _transition(transitions)
    n_states, n_actions, _ = tensor.shape
    reward = _rewards(rewards, n_states, n_actions)
    state_values = as_vector(values, "values")
    if state_values.size != n_states:
        raise ValueError("values length does not match the number of states")
    terminal_set = set(terminals or [])
    _check_probabilities(tensor, terminal_set)
    expected = np.einsum("saj,j->sa", tensor, state_values)
    if reward_convention == "standard":
        action_values = reward + discount * expected
    else:
        action_values = discount * (reward + expected)
    for state in terminal_set:
        action_values[state, :] = 0.0
    return {
        "action_values": to_list(action_values),
        "expected_successor_value": to_list(expected),
        "reward_convention": reward_convention,
        "gamma": discount,
        "shape": [n_states, n_actions],
    }


def bellman_backup(values, transitions, rewards, gamma, reward_convention="standard", terminals=None) -> dict:
    report = bellman_action_values(
        values, transitions, rewards, gamma, reward_convention=reward_convention, terminals=terminals
    )
    action_values = np.asarray(report["action_values"], dtype=float)
    best = np.max(action_values, axis=1)
    greedy = np.argmax(action_values, axis=1)
    return {
        **report,
        "state_values": to_list(best),
        "greedy_action": [int(v) for v in greedy],
        "tie_break": "lowest action index",
    }


def value_iteration(
    transitions,
    rewards,
    gamma,
    tolerance=1e-8,
    max_iterations=1000,
    reward_convention="standard",
    terminals=None,
    record_history=False,
) -> dict:
    tensor = _transition(transitions)
    n_states = tensor.shape[0]
    tol = float(tolerance)
    if tol <= 0:
        raise ValueError("tolerance must be positive")
    if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if max_iterations > 10000:
        raise ValueError("max_iterations is too large")
    values = np.zeros(n_states)
    history = []
    residual = None
    used = 0
    for iteration in range(1, max_iterations + 1):
        backup = bellman_backup(
            values,
            tensor,
            rewards,
            gamma,
            reward_convention=reward_convention,
            terminals=terminals,
        )
        new_values = np.asarray(backup["state_values"], dtype=float)
        residual = float(np.max(np.abs(new_values - values)))
        values = new_values
        used = iteration
        if record_history:
            history.append(to_list(values))
        if residual < tol:
            break
    final = bellman_backup(
        values, tensor, rewards, gamma, reward_convention=reward_convention, terminals=terminals
    )
    return {
        "values": to_list(values),
        "action_values": final["action_values"],
        "greedy_action": final["greedy_action"],
        "iterations": used,
        "residual": residual,
        "converged": residual is not None and residual < tol,
        "reward_convention": reward_convention,
        "history": history if record_history else None,
    }


def extract_greedy_policy(action_values) -> dict:
    matrix = as_matrix(action_values, "action_values")
    policy = np.argmax(matrix, axis=1)
    maxima = np.max(matrix, axis=1)
    return {
        "policy": [int(v) for v in policy],
        "state_values": to_list(maxima),
        "tie_break": "lowest action index",
    }


def policy_evaluation(
    policy,
    transitions,
    rewards,
    gamma,
    tolerance=1e-8,
    max_iterations=1000,
    reward_convention="standard",
    terminals=None,
) -> dict:
    tensor = _transition(transitions)
    n_states, n_actions, _ = tensor.shape
    action = np.asarray(policy, dtype=int).reshape(-1)
    if action.shape != (n_states,):
        raise ValueError("policy must contain one action per state")
    if np.any(action < 0) or np.any(action >= n_actions):
        raise ValueError("policy action is outside the action set")
    chosen_p = np.zeros((n_states, n_states))
    reward = _rewards(rewards, n_states, n_actions)
    chosen_r = np.zeros(n_states)
    for state, act in enumerate(action.tolist()):
        chosen_p[state] = tensor[state, act]
        chosen_r[state] = reward[state, act]
    values = np.zeros(n_states)
    terminal_set = set(terminals or [])
    discount = _gamma(gamma)
    residual = None
    used = 0
    tol = float(tolerance)
    for iteration in range(1, max_iterations + 1):
        expected = chosen_p @ values
        if reward_convention == "standard":
            new_values = chosen_r + discount * expected
        elif reward_convention == "discount_reward_and_successor":
            new_values = discount * (chosen_r + expected)
        else:
            raise ValueError(f"reward_convention must be one of {CONVENTIONS}")
        for state in terminal_set:
            new_values[state] = 0.0
        residual = float(np.max(np.abs(new_values - values)))
        values = new_values
        used = iteration
        if residual < tol:
            break
    return {
        "values": to_list(values),
        "iterations": used,
        "residual": residual,
        "converged": residual is not None and residual < tol,
        "reward_convention": reward_convention,
    }


def bounded_transition_row(x: int, y: int, width: int, height: int, outcomes, obstacles=None) -> dict:
    """Accumulate probability that would leave the grid, or hit an obstacle, onto the current cell."""

    if width <= 0 or height <= 0:
        raise ValueError("grid dimensions must be positive")
    blocked = {tuple(item) for item in (obstacles or [])}
    accumulated: dict[tuple[int, int], float] = {}
    total = 0.0
    for outcome in outcomes:
        if len(outcome) != 3:
            raise ValueError("each outcome is (probability, dx, dy)")
        probability, dx, dy = outcome
        probability = float(probability)
        if probability < 0:
            raise ValueError("outcome probability must be non-negative")
        total += probability
        nx = int(x) + int(dx)
        ny = int(y) + int(dy)
        if nx < 0 or ny < 0 or nx >= width or ny >= height or (nx, ny) in blocked:
            nx, ny = int(x), int(y)
        accumulated[(nx, ny)] = accumulated.get((nx, ny), 0.0) + probability
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"outcome probabilities sum to {total:.6g}, not 1")
    cells = [{"x": key[0], "y": key[1], "probability": value} for key, value in sorted(accumulated.items())]
    return {"cells": cells, "probability_sum": float(sum(item["probability"] for item in cells))}
