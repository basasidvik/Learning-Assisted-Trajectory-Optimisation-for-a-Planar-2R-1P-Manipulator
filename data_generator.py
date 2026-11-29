#!/usr/bin/env python3
"""Generate labelled, constrained rest-to-rest trajectories for a planar 2R--1P arm.

The generator is solver-first: it samples a scenario, creates a Cartesian path,
and keeps it only when a constrained optimiser and an independent validator
agree that the trajectory is feasible.  The saved trajectories are labels for a
pointwise or sequence NN proposal model; they are not NN outputs.

Problem solved for every sample (see document.txt)
--------------------------------------------------
* The start configuration ``q_0`` is fixed (the robot's current state).
* The goal is a Cartesian *position*.  The final configuration ``q_N`` is a
  decision variable, so the optimiser chooses the most efficient final
  posture (``--fix-goal`` restores a fixed final configuration).
* Motion is rest-to-rest: the robot is at rest before ``t = 0`` and after
  ``t = T``.  The path is time-scaled with a quintic (minimum-jerk) profile
  so the Cartesian speed is zero at both ends, and the start-up and stopping
  accelerations are constrained like every interior acceleration.

Output (plain CSV, opens directly in Excel / pandas)
----------------------------------------------------
``samples.csv``        one row per accepted trajectory (start, goal, final
                       state, solver and validation metrics).
``trajectories.csv``   one row per waypoint: sample_id, k, t, x_d, y_d,
                       theta1, theta2, l2.
``failures.csv``       one row per rejected attempt, with its start state,
                       goal and reason.
``failure_paths.csv``  the Cartesian path of each rejected attempt.
``config.json``        the exact generation settings.

Examples
--------
python3 data_generator.py generate --output data/generated_v2 --samples 500 --workers 8
python3 data_generator.py inspect --output data/generated_v2

Dependencies: numpy, scipy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

# The matrices here are tiny, so multi-threaded BLAS only adds overhead, and
# with --workers it oversubscribes the CPU (each process spawning a thread per
# core made solves ~15x slower).  Must be set before numpy is imported; an
# explicit value in the environment still wins.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import Bounds, least_squares, minimize


Array = np.ndarray
DATASET_VERSION = 3


@dataclass
class RobotConfig:
    """Kinematic model and conservative motion limits (SI units, radians)."""

    l1: float = 0.55
    q_min: tuple[float, float, float] = (-2.5, -2.5, 0.08)
    q_max: tuple[float, float, float] = (2.5, 2.5, 0.70)
    v_max: tuple[float, float, float] = (2.5, 2.5, 0.65)
    a_max: tuple[float, float, float] = (14.0, 14.0, 4.0)
    dt: float = 0.10
    q_scale: tuple[float, float, float] = (0.55, 0.55, 1.0)

    def arrays(self) -> tuple[Array, Array, Array, Array, Array]:
        return tuple(np.asarray(x, dtype=float) for x in (
            self.q_min, self.q_max, self.v_max, self.a_max, self.q_scale
        ))  # type: ignore[return-value]


@dataclass
class ObjectiveWeights:
    effort: float = 1.0
    smoothness: float = 0.12
    # Penalises third differences (jerk), including the jerk of starting from
    # and stopping to rest.  Without it the optimiser escapes a poorly
    # conditioned start posture at the acceleration limit in one step.
    jerk: float = 100.0
    conditioning: float = 0.004
    limits: float = 0.01
    condition_target: float = 3.0


@dataclass
class GenerationConfig:
    samples: int = 100
    waypoints: int = 31
    # Attempt cap for one run; None means 2x the samples still missing (min 100).
    max_attempts: int | None = None
    seed: int = 7
    solver_maxiter: int = 500
    tracking_tolerance: float = 1e-5
    constraint_tolerance: float = 2e-5
    fix_goal: bool = False
    # "standard": the v3 task distribution.  "hard": tasks for detour planning
    # (starts near joint limits, large joint moves, strong curves, arcs around
    # the base), labelled with the direct conventional-IK result (detour_labels.csv).
    difficulty: str = "standard"
    dataset_version: int = DATASET_VERSION
    robot: RobotConfig = field(default_factory=RobotConfig)
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)


# Settings that may change between resumed runs without changing the data.
_RESUMABLE_KEYS = {"samples", "max_attempts"}


# --------------------------------------------------------------------------
# Kinematics
# --------------------------------------------------------------------------

def forward_kinematics(q: Array, l1: float) -> Array:
    """Return XY position(s) for q shaped (..., 3)."""
    q = np.asarray(q, dtype=float)
    phi = q[..., 0] + q[..., 1]
    return np.stack((
        l1 * np.cos(q[..., 0]) + q[..., 2] * np.cos(phi),
        l1 * np.sin(q[..., 0]) + q[..., 2] * np.sin(phi),
    ), axis=-1)


def jacobian(q: Array, l1: float) -> Array:
    """Analytical 2 x 3 position Jacobian; q may be (3,) or (n, 3)."""
    q = np.asarray(q, dtype=float)
    t1, l2 = q[..., 0], q[..., 2]
    phi = q[..., 0] + q[..., 1]
    s1, c1, sp, cp = np.sin(t1), np.cos(t1), np.sin(phi), np.cos(phi)
    row_x = np.stack((-l1 * s1 - l2 * sp, -l2 * sp, cp), axis=-1)
    row_y = np.stack((l1 * c1 + l2 * cp, l2 * cp, sp), axis=-1)
    return np.stack((row_x, row_y), axis=-2)


def condition_numbers(q: Array, robot: RobotConfig) -> Array:
    """Condition number of the scaled task Jacobian for every configuration in q (n, 3)."""
    _, _, _, _, scale = robot.arrays()
    singular_values = np.linalg.svd(jacobian(np.atleast_2d(q), robot.l1) * scale,
                                    compute_uv=False)
    return singular_values[:, 0] / np.maximum(singular_values[:, -1], 1e-12)


def conditioning(q: Array, robot: RobotConfig) -> float:
    """Condition number of the scaled task Jacobian at one configuration."""
    return float(condition_numbers(np.asarray(q, dtype=float)[None, :], robot)[0])


# --------------------------------------------------------------------------
# Rest-to-rest finite differences
# --------------------------------------------------------------------------

def velocities(q: Array, dt: float) -> Array:
    """Velocities between consecutive waypoints, shape (n-1, 3)."""
    return np.diff(q, axis=0) / dt


def rest_accelerations(q: Array, dt: float) -> Array:
    """Accelerations at every waypoint, assuming the robot is at rest before q_0 and after q_N.

    The trajectory is padded with a held copy of each endpoint, so row 0 is the
    start-up acceleration (q_1 - q_0)/dt^2 and row n-1 is the stopping
    acceleration (q_{N-1} - q_N)/dt^2.  Shape (n, 3).
    """
    padded = np.vstack((q[:1], q, q[-1:]))
    return (padded[2:] - 2.0 * padded[1:-1] + padded[:-2]) / dt ** 2


def rest_jerks(q: Array, dt: float) -> Array:
    """Third differences assuming rest before q_0 and after q_N (two held copies each side). Shape (n+1, 3)."""
    padded = np.vstack((q[:1], q[:1], q, q[-1:], q[-1:]))
    return np.diff(padded, n=3, axis=0) / dt ** 3


def _difference_operators(n: int) -> tuple[Array, Array, Array]:
    """Matrices D1, D2, D3 with velocities(q, 1) == D1 @ q, rest_accelerations(q, 1) == D2 @ q, etc."""
    identity = np.eye(n)
    return velocities(identity, 1.0), rest_accelerations(identity, 1.0), rest_jerks(identity, 1.0)


# --------------------------------------------------------------------------
# Scenario sampling
# --------------------------------------------------------------------------

# Task-distribution settings per difficulty: (limit margin fraction, max joint move,
# max path curve amplitude [m], probability of an arc around the base).
_DIFFICULTY = {
    "standard": (0.12, (0.85, 0.95, 0.18), 0.25, 0.0),
    "hard": (0.02, (1.6, 1.8, 0.40), 0.40, 0.25),
}


def _sample_endpoints(rng: np.random.Generator, robot: RobotConfig,
                      difficulty: str = "standard") -> tuple[Array, Array]:
    """Sample a start configuration and a nearby reference goal configuration.

    The reference goal only defines a goal position that is guaranteed to be
    reachable; unless ``fix_goal`` is set, the optimiser chooses the final
    configuration itself.
    """
    margin_fraction, max_move, _, _ = _DIFFICULTY[difficulty]
    q_min, q_max, _, _, _ = robot.arrays()
    margin = margin_fraction * (q_max - q_min)
    start = rng.uniform(q_min + margin, q_max - margin)
    max_delta = np.array(max_move)
    goal = np.clip(start + rng.uniform(-max_delta, max_delta), q_min + margin, q_max - margin)
    return start, goal


def time_scaling(n: int) -> Array:
    """Quintic (minimum-jerk) progress s(t) in [0, 1] with zero velocity and acceleration at both ends."""
    t = np.linspace(0.0, 1.0, n)
    return 10.0 * t ** 3 - 15.0 * t ** 4 + 6.0 * t ** 5


def make_cartesian_path(start_xy: Array, goal_xy: Array, n: int, rng: np.random.Generator,
                        difficulty: str = "standard") -> tuple[Array, str]:
    """Create a rest-to-rest line, arc-like Bezier, or sinusoidal path with fixed endpoints.

    The "hard" distribution also draws arcs around the robot base (polar
    interpolation) and stronger curves.  The "standard" distribution draws
    exactly the same random numbers as before, so existing datasets resume
    identically.
    """
    _, _, amplitude_cap, arc_probability = _DIFFICULTY[difficulty]
    s = time_scaling(n)
    if arc_probability and rng.random() < arc_probability:
        r0, r1 = float(np.linalg.norm(start_xy)), float(np.linalg.norm(goal_xy))
        a0 = float(np.arctan2(start_xy[1], start_xy[0]))
        sweep = (float(np.arctan2(goal_xy[1], goal_xy[0])) - a0 + np.pi) % (2 * np.pi) - np.pi
        radius, angle = r0 + s * (r1 - r0), a0 + s * sweep
        return np.column_stack((radius * np.cos(angle), radius * np.sin(angle))), "arc"
    chord = goal_xy - start_xy
    length = float(np.linalg.norm(chord))
    if length < 1e-9:
        return np.repeat(start_xy[None, :], n, axis=0), "stationary"
    normal = np.array([-chord[1], chord[0]]) / length
    family = rng.choice(["line", "bezier", "sine"], p=[0.35, 0.35, 0.30]).item()
    line = start_xy[None, :] + s[:, None] * chord
    maximum_amplitude = (min(amplitude_cap, 0.55 * length) if difficulty == "standard"
                         else min(amplitude_cap, 0.8 * length))
    # Short endpoint moves still need a valid, proportionally small curve.
    amplitude = rng.uniform(0.15 * maximum_amplitude, maximum_amplitude) * rng.choice([-1.0, 1.0])
    if family == "line":
        return line, family
    if family == "sine":
        return line + (amplitude * np.sin(np.pi * s))[:, None] * normal, family
    # Cubic Bezier, with two equal lateral control offsets. Endpoints are exact.
    control_1 = start_xy + chord / 3.0 + amplitude * normal
    control_2 = start_xy + 2.0 * chord / 3.0 + amplitude * normal
    path = ((1 - s) ** 3)[:, None] * start_xy
    path += (3 * (1 - s) ** 2 * s)[:, None] * control_1
    path += (3 * (1 - s) * s ** 2)[:, None] * control_2
    path += (s ** 3)[:, None] * goal_xy
    return path, family


# --------------------------------------------------------------------------
# Optimisation
# --------------------------------------------------------------------------

def _warm_start(path_xy: Array, q_start: Array, q_goal: Array, cfg: GenerationConfig) -> Array | None:
    """Build a tracking-feasible initial guess by projecting each waypoint to IK.

    With a free goal, each waypoint is regularised towards the previous
    solution (continuation from the start state), so the guess stays on the
    start configuration's branch.  With a fixed goal, waypoints are
    regularised towards the joint-space interpolation between start and goal.
    """
    robot = cfg.robot
    q_min, q_max, _, _, scale = robot.arrays()
    n = len(path_xy)
    interpolation = np.linspace(q_start, q_goal, n)
    result = np.empty((n, 3), dtype=float)
    result[0] = q_start
    last = n - 1
    if cfg.fix_goal:
        result[-1] = q_goal
        last = n - 2
    for k in range(1, last + 1):
        target = path_xy[k]
        reference = interpolation[k] if cfg.fix_goal else result[k - 1]

        def residual(q: Array) -> Array:
            # Position is strongly prioritised; the second term picks a continuous branch.
            return np.r_[30.0 * (forward_kinematics(q, robot.l1) - target), 0.03 * (q - reference) * scale]

        fit = least_squares(residual, np.clip(reference, q_min, q_max), bounds=(q_min, q_max), max_nfev=160)
        if np.linalg.norm(forward_kinematics(fit.x, robot.l1) - target) > 3e-5:
            return None
        result[k] = fit.x
    return result


def trajectory_cost_and_gradient(q: Array, robot: RobotConfig, weights: ObjectiveWeights,
                                 operators: tuple[Array, Array, Array] | None = None) -> tuple[float, Array]:
    """Weighted effort + smoothness + jerk (incl. start/stop) + conditioning + joint-limit cost.

    Returns the cost and its exact gradient with respect to q (shape (n, 3)).
    The conditioning gradient uses central differences per waypoint, which is
    exact to ~1e-9 because each condition number depends only on its own q_k.
    """
    q = np.asarray(q, dtype=float)
    q_min, q_max, _, _, scale = robot.arrays()
    d1, d2, d3 = operators if operators is not None else _difference_operators(len(q))
    cost, gradient = 0.0, np.zeros_like(q)
    # Quadratic terms w * ||(D q) * scale||^2 (unit time step, as in document.txt).
    for weight, operator in ((weights.effort, d1), (weights.smoothness, d2), (weights.jerk, d3)):
        if weight:
            residual = (operator @ q) * scale
            cost += weight * float(np.sum(residual * residual))
            gradient += 2.0 * weight * (operator.T @ (residual * scale))
    if weights.conditioning:
        excess = condition_numbers(q, robot) - weights.condition_target
        active = np.maximum(0.0, excess)
        cost += weights.conditioning * float(np.sum(active * active))
        if np.any(active > 0):
            step = 1e-6
            for j in range(3):
                offset = np.zeros(3)
                offset[j] = step
                derivative = (condition_numbers(q + offset, robot) - condition_numbers(q - offset, robot)) / (2 * step)
                gradient[:, j] += weights.conditioning * 2.0 * active * derivative
    if weights.limits:
        midpoint, half_range = (q_min + q_max) / 2.0, (q_max - q_min) / 2.0
        # A bounded soft penalty keeps the solver away from limits without singular barriers.
        normalised = (q - midpoint) / half_range
        cost += weights.limits * float(np.sum(normalised ** 8))
        gradient += weights.limits * 8.0 * normalised ** 7 / half_range
    return cost, gradient


def trajectory_cost(q: Array, robot: RobotConfig, weights: ObjectiveWeights) -> float:
    """Total objective value of a trajectory (see trajectory_cost_and_gradient)."""
    return trajectory_cost_and_gradient(q, robot, weights)[0]


def solve_trajectory(path_xy: Array, q_start: Array, q_goal: Array,
                     cfg: GenerationConfig, initial: Array | None = None,
                     proposal: Array | None = None, proposal_weight: float = 0.0,
                     path_tolerance: float = 0.0) -> tuple[Array | None, dict[str, Any]]:
    """Solve the rest-to-rest constrained trajectory problem and return solver diagnostics.

    ``q_start`` is always fixed.  ``q_goal`` is fixed only when ``cfg.fix_goal``
    is set; otherwise it is used only for reachability and the final
    configuration is optimised subject to reaching ``path_xy[-1]``.

    ``initial`` (n, 3) replaces the IK warm start, e.g. with an NN proposal;
    it is clipped to the joint bounds and need not be feasible.

    ``proposal`` with ``proposal_weight`` (lambda_p in document.txt) adds
    lambda_p * sum_k ||S_q (q_k - proposal_k)||^2 to the objective, so the
    solution stays near the proposal where that costs little.  Hard
    constraints are unchanged.  The returned diagnostics "objective" includes
    this term; use trajectory_cost() for the plain objective.

    ``path_tolerance`` (epsilon_p in document.txt, metres) replaces exact
    tracking by ||p(q_k) - p_d,k|| <= epsilon_p at every free waypoint
    (the permitted Cartesian deviation).  0 means exact tracking.  An
    ``initial`` guess is required then, since the IK warm start needs a
    reachable path (see workspace_projection).
    """
    robot, weights = cfg.robot, cfg.weights
    q_min, q_max, v_max, a_max, _ = robot.arrays()
    n = len(path_xy)
    if initial is None:
        initial = _warm_start(path_xy, q_start, q_goal, cfg)
        if initial is None:
            return None, {"reason": "warm_start_ik_failed"}
    else:
        initial = np.clip(np.asarray(initial, dtype=float), q_min, q_max)

    free = slice(1, n - 1) if cfg.fix_goal else slice(1, n)
    free_count = (n - 2) if cfg.fix_goal else (n - 1)

    def assemble(x: Array) -> Array:
        q = np.empty((n, 3), dtype=float)
        q[0] = q_start
        if cfg.fix_goal:
            q[-1] = q_goal
        q[free] = x.reshape(free_count, 3)
        return q

    operators = _difference_operators(n)
    d1, d2, _ = operators

    scale = robot.arrays()[4]
    anchor = None if proposal is None or proposal_weight <= 0 else np.asarray(proposal, dtype=float)

    def objective(x: Array) -> tuple[float, Array]:
        q = assemble(x)
        cost, gradient = trajectory_cost_and_gradient(q, robot, weights, operators)
        if anchor is not None:
            offset = (q - anchor) * scale
            cost += proposal_weight * float(np.sum(offset * offset))
            gradient = gradient + 2.0 * proposal_weight * offset * scale
        return cost, gradient[free].ravel()

    def equality(x: Array) -> Array:
        q = assemble(x)
        return (forward_kinematics(q[free], robot.l1) - path_xy[free]).ravel()

    def equality_jacobian(x: Array) -> Array:
        # Waypoint k's position depends only on q_k: block-diagonal 2x3 Jacobians.
        blocks = jacobian(assemble(x)[free], robot.l1)
        matrix = np.zeros((2 * free_count, 3 * free_count))
        for k, block in enumerate(blocks):
            matrix[2 * k:2 * k + 2, 3 * k:3 * k + 3] = block
        return matrix

    def inequalities(x: Array) -> Array:
        q = assemble(x)
        velocity = velocities(q, robot.dt)
        acceleration = rest_accelerations(q, robot.dt)
        return np.r_[
            (v_max - velocity).ravel(), (v_max + velocity).ravel(),
            (a_max - acceleration).ravel(), (a_max + acceleration).ravel(),
        ]

    # Velocity and acceleration are linear in q, so their Jacobian is constant.
    velocity_jac = np.kron(d1[:, free], np.eye(3)) / robot.dt
    acceleration_jac = np.kron(d2[:, free], np.eye(3)) / robot.dt ** 2
    inequality_jac = np.vstack((-velocity_jac, velocity_jac, -acceleration_jac, acceleration_jac))

    def tolerance_constraint(x: Array) -> Array:
        q = assemble(x)
        error = forward_kinematics(q[free], robot.l1) - path_xy[free]
        return path_tolerance ** 2 - np.sum(error * error, axis=1)

    def tolerance_jacobian(x: Array) -> Array:
        q = assemble(x)
        error = forward_kinematics(q[free], robot.l1) - path_xy[free]
        blocks = jacobian(q[free], robot.l1)
        matrix = np.zeros((free_count, 3 * free_count))
        for k in range(free_count):
            matrix[k, 3 * k:3 * k + 3] = -2.0 * error[k] @ blocks[k]
        return matrix

    if path_tolerance > 0:
        constraints = [{"type": "ineq", "fun": inequalities, "jac": lambda x: inequality_jac},
                       {"type": "ineq", "fun": tolerance_constraint, "jac": tolerance_jacobian}]
    else:
        constraints = [{"type": "eq", "fun": equality, "jac": equality_jacobian},
                       {"type": "ineq", "fun": inequalities, "jac": lambda x: inequality_jac}]
    bounds = Bounds(np.tile(q_min, free_count), np.tile(q_max, free_count))
    result = minimize(
        objective, initial[free].ravel(), jac=True, method="SLSQP", bounds=bounds,
        constraints=constraints,
        options={"maxiter": cfg.solver_maxiter, "ftol": 1e-9, "disp": False},
    )
    diagnostics = {
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "iterations": int(getattr(result, "nit", -1)), "objective": float(result.fun),
    }
    if not result.success:
        diagnostics["reason"] = "solver_failed"
        return None, diagnostics
    return assemble(result.x), diagnostics


def validate_trajectory(q: Array, path_xy: Array, cfg: GenerationConfig,
                        q_start: Array | None = None, q_goal: Array | None = None) -> tuple[bool, dict[str, float]]:
    """Independent post-solve validation; never use solver success as proof of feasibility.

    Checks Cartesian tracking at every waypoint (including the goal), joint
    bounds, velocity limits, rest-to-rest acceleration limits (including
    start-up and stopping), and, when given, the fixed start/goal states.
    """
    q = np.asarray(q, dtype=float)
    q_min, q_max, v_max, a_max, _ = cfg.robot.arrays()
    tracking_error = np.linalg.norm(forward_kinematics(q, cfg.robot.l1) - path_xy, axis=1)
    velocity = velocities(q, cfg.robot.dt)
    acceleration = rest_accelerations(q, cfg.robot.dt)
    bound_violation = max(float(np.max(q_min - q)), float(np.max(q - q_max)), 0.0)
    velocity_violation = max(float(np.max(np.abs(velocity) - v_max, initial=0.0)), 0.0)
    acceleration_violation = max(float(np.max(np.abs(acceleration) - a_max)), 0.0)
    boundary_acceleration = np.abs(acceleration[[0, -1]]) / a_max
    start_error = float(np.max(np.abs(q[0] - q_start))) if q_start is not None else 0.0
    goal_error = (float(np.max(np.abs(q[-1] - q_goal)))
                  if (q_goal is not None and cfg.fix_goal) else 0.0)
    kappa = condition_numbers(q, cfg.robot)
    metrics = {
        "max_tracking_error": float(np.max(tracking_error)),
        "max_bound_violation": bound_violation,
        "max_velocity_violation": velocity_violation,
        "max_acceleration_violation": acceleration_violation,
        "max_boundary_acceleration_ratio": float(np.max(boundary_acceleration)),
        "max_jerk_scaled": float(np.max(np.abs(rest_jerks(q, cfg.robot.dt)) / a_max) * cfg.robot.dt),
        "start_state_error": start_error,
        "goal_state_error": goal_error,
        "max_condition_number": float(np.max(kappa)),
        "mean_condition_number": float(np.mean(kappa)),
    }
    feasible = (metrics["max_tracking_error"] <= cfg.tracking_tolerance and
                bound_violation <= cfg.constraint_tolerance and
                velocity_violation <= cfg.constraint_tolerance and
                acceleration_violation <= cfg.constraint_tolerance and
                start_error <= cfg.constraint_tolerance and
                goal_error <= cfg.constraint_tolerance)
    return feasible, metrics


# --------------------------------------------------------------------------
# Conventional IK and reachability (used to label hard tasks)
# --------------------------------------------------------------------------

def _secondary_gradient(q: Array, robot: RobotConfig, condition_weight: float) -> Array:
    """Gradient of h(q) = sum(((q - mid) / half)^2) + condition_weight * kappa(q)."""
    q_min, q_max, _, _, _ = robot.arrays()
    mid, half = (q_min + q_max) / 2.0, (q_max - q_min) / 2.0
    gradient = 2.0 * (q - mid) / half ** 2
    if condition_weight:
        step = 1e-6
        offsets = np.eye(3) * step
        kappa = condition_numbers(np.vstack((q + offsets, q - offsets)), robot)
        gradient = gradient + condition_weight * (kappa[:3] - kappa[3:]) / (2 * step)
    return gradient


def resolved_rate_ik(path: Array, q_start: Array, robot: RobotConfig, null_space_gain: float = 0.0,
                     condition_weight: float = 0.1, newton_steps: int = 8, tolerance: float = 1e-9) -> Array:
    """Conventional waypoint-by-waypoint differential IK with a weighted pseudo-inverse.

    Joint changes are measured in scaled coordinates (S_q), the same metric
    as the optimiser's effort term.  With ``null_space_gain`` > 0 the first
    step at each waypoint adds -gain * (I - J+ J) * grad h in the null space
    (gradient projection).  Results are clipped to the joint bounds; clipping
    can cost tracking accuracy, which the validator reports.
    """
    q_min, q_max, _, _, scale = robot.arrays()
    trajectory = np.empty((len(path), 3))
    trajectory[0] = q = np.asarray(q_start, dtype=float).copy()
    for k in range(1, len(path)):
        for step in range(newton_steps):
            error = path[k] - forward_kinematics(q, robot.l1)
            if step > 0 and np.linalg.norm(error) < tolerance:
                break
            j_scaled = jacobian(q, robot.l1) * scale
            pinv = np.linalg.pinv(j_scaled)
            du = pinv @ error
            if null_space_gain and step == 0:
                projector = np.eye(3) - pinv @ j_scaled
                du = du - null_space_gain * projector @ (scale * _secondary_gradient(q, robot, condition_weight))
            q = np.clip(q + scale * du, q_min, q_max)
        trajectory[k] = q
    return trajectory


def reachable_waypoints(path: Array, robot: RobotConfig, samples: int = 4001) -> Array:
    """Exact per-waypoint reachability within the joint limits (boolean per waypoint).

    For a fixed theta1 the configuration reaching p is unique: l2 = |p - elbow|
    and theta1 + theta2 = atan2(p - elbow).  A point is reachable if some
    theta1 in its range gives theta2 and l2 within their ranges.  The theta1
    sweep is dense (4001 values over 5 rad); a point declared unreachable is
    outside the workspace up to that resolution.
    """
    q_min, q_max, _, _, _ = robot.arrays()
    theta1 = np.linspace(q_min[0], q_max[0], samples)[None, :]
    dx = path[:, 0:1] - robot.l1 * np.cos(theta1)
    dy = path[:, 1:2] - robot.l1 * np.sin(theta1)
    l2 = np.hypot(dx, dy)
    theta2 = (np.arctan2(dy, dx) - theta1 + np.pi) % (2 * np.pi) - np.pi
    ok = (l2 >= q_min[2]) & (l2 <= q_max[2]) & (theta2 >= q_min[1]) & (theta2 <= q_max[1])
    return ok.any(axis=1)


def _closest_in_reach(path: Array, robot: RobotConfig, theta1: Array) -> tuple[Array, Array, Array]:
    """For every (waypoint, theta1) pair: the closest reachable point's distance, theta2 and l2.

    With theta1 fixed, the end-effector lies in an annular sector around the
    elbow (l2 within its range, theta2 within its range).  If the target's
    direction is inside the angular range, the closest point has the same
    direction and the clamped radius; otherwise it lies on the nearer boundary
    ray, at the target's projection onto that ray clamped to the l2 range.
    """
    q_min, q_max, _, _, _ = robot.arrays()
    ex, ey = robot.l1 * np.cos(theta1), robot.l1 * np.sin(theta1)
    dx, dy = path[:, 0:1] - ex, path[:, 1:2] - ey
    radius = np.hypot(dx, dy)
    relative = (np.arctan2(dy, dx) - theta1 + np.pi) % (2 * np.pi) - np.pi
    theta2 = np.clip(relative, q_min[1], q_max[1])
    projected = radius * np.maximum(np.cos(relative - theta2), 0.0)  # = radius inside the range
    l2 = np.clip(projected, q_min[2], q_max[2])
    px = ex + l2 * np.cos(theta1 + theta2)
    py = ey + l2 * np.sin(theta1 + theta2)
    distance = np.hypot(px - path[:, 0:1], py - path[:, 1:2])
    return distance, theta2, l2


def workspace_distance(path: Array, robot: RobotConfig, samples: int = 4001) -> Array:
    """Distance (m) from every waypoint to the reachable workspace (0 if reachable)."""
    q_min, q_max, _, _, _ = robot.arrays()
    theta1 = np.linspace(q_min[0], q_max[0], samples)[None, :]
    return _closest_in_reach(np.asarray(path, dtype=float), robot, theta1)[0].min(axis=1)


def workspace_projection(path: Array, q_start: Array, robot: RobotConfig,
                         samples: int = 4001) -> tuple[Array, Array]:
    """Joint trajectory to the closest reachable point of every waypoint, plus those distances.

    Among equally close configurations (a whole theta1 interval when the
    point is reachable) it takes theta1 nearest the previous waypoint's, so
    the result is a continuous starting guess on the start configuration's
    branch.  Waypoint 0 is the start configuration itself.
    """
    q_min, q_max, _, _, _ = robot.arrays()
    path = np.asarray(path, dtype=float)
    grid = np.linspace(q_min[0], q_max[0], samples)
    distance, theta2, l2 = _closest_in_reach(path, robot, grid[None, :])
    q = np.empty((len(path), 3))
    q[0] = q_start
    best = np.empty(len(path))
    best[0] = 0.0
    for k in range(1, len(path)):
        near_best = distance[k] <= distance[k].min() + 1e-9
        candidates = np.where(near_best)[0]
        j = candidates[np.argmin(np.abs(grid[candidates] - q[k - 1, 0]))]
        q[k] = (grid[j], theta2[k, j], l2[k, j])
        best[k] = distance[k, j]
    return q, best


def _direct_ik_label(q_direct: Array, path_xy: Array, q_start: Array, cfg: GenerationConfig) -> dict[str, Any]:
    valid, metrics = validate_trajectory(q_direct, path_xy, cfg, q_start)
    reasons = [name for name, bad in (
        ("path", metrics["max_tracking_error"] > cfg.tracking_tolerance),
        ("bounds", metrics["max_bound_violation"] > cfg.constraint_tolerance),
        ("velocity", metrics["max_velocity_violation"] > cfg.constraint_tolerance),
        ("acceleration", metrics["max_acceleration_violation"] > cfg.constraint_tolerance)) if bad]
    return {"direct_ik_valid": bool(valid), "direct_ik_failure": "+".join(reasons),
            "direct_ik_path_error_mm": 1000 * metrics["max_tracking_error"],
            "direct_ik_cost": trajectory_cost(q_direct, cfg.robot, cfg.weights)}


def _solve_multistart(path_xy: Array, q_start: Array, q_goal: Array, q_direct: Array,
                      cfg: GenerationConfig) -> tuple[Array | None, dict[str, Any], str]:
    """Hard tasks: try several starting guesses until one gives a valid trajectory."""
    from dataclasses import replace
    fixed = replace(cfg, fix_goal=True)
    starts = [("continuation", lambda: None),
              ("interpolation", lambda: _warm_start(path_xy, q_start, q_goal, fixed)),
              ("joint_line", lambda: np.linspace(q_start, q_goal, len(path_xy))),
              ("direct_ik", lambda: q_direct)]
    solver: dict[str, Any] = {}
    for name, make in starts:
        initial = make()
        if name != "continuation" and initial is None:
            continue
        q, solver = solve_trajectory(path_xy, q_start, q_goal, cfg, initial=initial)
        if q is not None and validate_trajectory(q, path_xy, cfg, q_start, q_goal)[0]:
            return q, solver, name
    return None, solver, ""


def generate_candidate(attempt: int, cfg: GenerationConfig) -> dict[str, Any]:
    """Create, solve, and validate one deterministic candidate scenario.

    This function has no filesystem side effects, so it is safe to execute in
    a worker process. The parent process is the only writer of dataset files.

    Hard tasks are additionally labelled for detour planning: the direct
    conventional-IK trajectory is validated, the optimiser tries several
    starting guesses, and failed tasks get an exact reachability check.
    """
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, attempt]))
    q_start, q_goal = _sample_endpoints(rng, cfg.robot, cfg.difficulty)
    path_xy, path_family = make_cartesian_path(
        forward_kinematics(q_start, cfg.robot.l1), forward_kinematics(q_goal, cfg.robot.l1),
        cfg.waypoints, rng, cfg.difficulty,
    )
    record: dict[str, Any] = {"attempt": attempt, "path_family": path_family,
                              "q_start": q_start, "q_goal": q_goal, "path_xy": path_xy}
    if cfg.difficulty == "standard":
        q, solver = solve_trajectory(path_xy, q_start, q_goal, cfg)
    else:
        q_direct = resolved_rate_ik(path_xy, q_start, cfg.robot)
        record["detour"] = _direct_ik_label(q_direct, path_xy, q_start, cfg)
        q, solver, solved_from = _solve_multistart(path_xy, q_start, q_goal, q_direct, cfg)
        record["detour"]["solved_from"] = solved_from
    record["solver"] = solver
    if q is None:
        record["kind"] = "solver_failure"
    else:
        valid, metrics = validate_trajectory(q, path_xy, cfg, q_start, q_goal)
        record["metrics"] = metrics
        record["q_trajectory"] = q
        record["kind"] = "accepted" if valid else "validation_failure"
    if "detour" in record:
        label = record["detour"]
        if record["kind"] == "accepted":
            label["category"] = "direct_ok" if label["direct_ik_valid"] else "needs_detour"
            label["direct_ik_cost_ratio"] = label["direct_ik_cost"] / trajectory_cost(q, cfg.robot, cfg.weights)
            label["unreachable_waypoints"] = 0
        else:
            unreachable = int((~reachable_waypoints(path_xy, cfg.robot)).sum())
            label["unreachable_waypoints"] = unreachable
            label["category"] = "unreachable_path" if unreachable else "no_solution_found"
            label["direct_ik_cost_ratio"] = ""
    return record


# --------------------------------------------------------------------------
# CSV storage
# --------------------------------------------------------------------------

METRIC_COLUMNS = [
    "max_tracking_error", "max_bound_violation", "max_velocity_violation",
    "max_acceleration_violation", "max_boundary_acceleration_ratio", "max_jerk_scaled",
    "start_state_error", "goal_state_error", "max_condition_number", "mean_condition_number",
]
SAMPLE_COLUMNS = [
    "sample_id", "attempt", "path_family", "waypoints", "dt", "duration",
    "start_theta1", "start_theta2", "start_l2", "start_x", "start_y",
    "goal_x", "goal_y", "final_theta1", "final_theta2", "final_l2",
    "path_length", "solver_objective", "solver_iterations", *METRIC_COLUMNS,
]
TRAJECTORY_COLUMNS = ["sample_id", "k", "t", "x_d", "y_d", "theta1", "theta2", "l2"]
FAILURE_COLUMNS = [
    "attempt", "path_family", "kind", "reason", "solver_message",
    "start_theta1", "start_theta2", "start_l2", "start_x", "start_y", "goal_x", "goal_y",
    *METRIC_COLUMNS,
]
FAILURE_PATH_COLUMNS = ["attempt", "k", "x_d", "y_d"]
# Hard datasets only: one row per attempt (accepted or failed).
#   category: direct_ok          conventional IK already valid
#             needs_detour       conventional IK invalid, optimiser found a valid trajectory
#             unreachable_path   some waypoint lies outside the reachable workspace (proven infeasible)
#             no_solution_found  all waypoints reachable, but no valid trajectory from any start
DETOUR_COLUMNS = [  # first two columns are never empty (the reader treats empty ones as half-written)
    "attempt", "category", "sample_id", "direct_ik_valid", "direct_ik_failure", "direct_ik_path_error_mm",
    "direct_ik_cost_ratio", "solved_from", "unreachable_waypoints",
]


class DatasetFiles:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.config = output / "config.json"
        self.samples = output / "samples.csv"
        self.trajectories = output / "trajectories.csv"
        self.failures = output / "failures.csv"
        self.failure_paths = output / "failure_paths.csv"
        self.detour_labels = output / "detour_labels.csv"


def _read_rows(path: Path, columns: list[str]) -> tuple[list[dict[str, str]], bool]:
    """Read complete rows; return (rows, damaged) where damaged means a row had to be dropped."""
    if not path.exists() or path.stat().st_size == 0:
        return [], False
    rows: list[dict[str, str]] = []
    damaged = False
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != columns:
            raise RuntimeError(f"{path} has unexpected columns; use a new --output directory.")
        for values in reader:
            if len(values) != len(columns) or any(v == "" for v in values[:2]):
                damaged = True  # partially written line from an interrupted run
                continue
            rows.append(dict(zip(columns, values)))
    return rows, damaged


def _rewrite(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _append(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _recover(files: DatasetFiles) -> tuple[int, int]:
    """Repair an interrupted run; return (accepted samples, largest recorded attempt).

    Summary rows are written last, so waypoint rows without a summary row (or
    failure paths without a failure row) belong to an unfinished write and are
    removed.
    """
    samples, damaged_s = _read_rows(files.samples, SAMPLE_COLUMNS)
    failures, damaged_f = _read_rows(files.failures, FAILURE_COLUMNS)
    if damaged_s:
        _rewrite(files.samples, SAMPLE_COLUMNS, samples)
    if damaged_f:
        _rewrite(files.failures, FAILURE_COLUMNS, failures)
    for index, row in enumerate(samples, start=1):
        if int(row["sample_id"]) != index:
            raise RuntimeError(f"{files.samples} sample_id sequence is broken at row {index}.")
    sample_ids = {row["sample_id"] for row in samples}
    failure_ids = {row["attempt"] for row in failures}
    finished_attempts = {row["attempt"] for row in samples} | failure_ids
    for path, columns, key, valid in (
        (files.trajectories, TRAJECTORY_COLUMNS, "sample_id", sample_ids),
        (files.failure_paths, FAILURE_PATH_COLUMNS, "attempt", failure_ids),
        (files.detour_labels, DETOUR_COLUMNS, "attempt", finished_attempts),
    ):
        rows, damaged = _read_rows(path, columns)
        kept = [row for row in rows if row[key] in valid]
        if damaged or len(kept) != len(rows):
            _rewrite(path, columns, kept)
    attempts = [int(row["attempt"]) for row in samples + failures]
    return len(samples), max(attempts, default=0)


def _check_config(files: DatasetFiles, cfg: GenerationConfig) -> None:
    """Refuse to append to a directory generated with different settings."""
    current = json.loads(json.dumps(asdict(cfg)))  # tuples -> lists, as stored on disk
    if files.config.exists():
        previous = json.loads(files.config.read_text(encoding="utf-8"))
        previous.setdefault("difficulty", "standard")  # datasets made before the setting existed
        differing = sorted(k for k in set(previous) | set(current)
                           if k not in _RESUMABLE_KEYS and previous.get(k) != current.get(k))
        if differing:
            raise RuntimeError(
                f"{files.output} was generated with different settings ({', '.join(differing)}). "
                "Use a new --output directory so datasets are never mixed.")
    elif any(files.output.glob("*.jsonl")) or (files.output / "accepted").exists():
        raise RuntimeError(f"{files.output} contains an older dataset format; use a new --output directory.")
    files.output.mkdir(parents=True, exist_ok=True)
    files.config.write_text(json.dumps(current, indent=2), encoding="utf-8")


def _metric_values(record: dict[str, Any]) -> dict[str, Any]:
    metrics = record.get("metrics", {})
    return {name: metrics.get(name, "") for name in METRIC_COLUMNS}


def _start_goal_values(record: dict[str, Any], l1: float) -> dict[str, float]:
    q_start, path_xy = record["q_start"], record["path_xy"]
    start_xy = forward_kinematics(q_start, l1)
    return {"start_theta1": q_start[0], "start_theta2": q_start[1], "start_l2": q_start[2],
            "start_x": start_xy[0], "start_y": start_xy[1],
            "goal_x": path_xy[-1, 0], "goal_y": path_xy[-1, 1]}


def _persist_label(files: DatasetFiles, record: dict[str, Any], sample_id: int | str) -> None:
    """Hard datasets: write the detour label before the row that marks the attempt complete."""
    if "detour" in record:
        label = record["detour"]
        _append(files.detour_labels, DETOUR_COLUMNS, [{
            "attempt": record["attempt"], "sample_id": sample_id,
            **{c: label.get(c, "") for c in DETOUR_COLUMNS if c not in ("attempt", "sample_id")}}])


def _persist_accepted(files: DatasetFiles, record: dict[str, Any], sample_id: int, cfg: GenerationConfig) -> None:
    _persist_label(files, record, sample_id)
    q, path_xy = record["q_trajectory"], record["path_xy"]
    dt = cfg.robot.dt
    _append(files.trajectories, TRAJECTORY_COLUMNS, [
        {"sample_id": sample_id, "k": k, "t": k * dt, "x_d": path_xy[k, 0], "y_d": path_xy[k, 1],
         "theta1": q[k, 0], "theta2": q[k, 1], "l2": q[k, 2]}
        for k in range(len(q))
    ])
    summary = {
        "sample_id": sample_id, "attempt": record["attempt"], "path_family": record["path_family"],
        "waypoints": len(q), "dt": dt, "duration": (len(q) - 1) * dt,
        **_start_goal_values(record, cfg.robot.l1),
        "final_theta1": q[-1, 0], "final_theta2": q[-1, 1], "final_l2": q[-1, 2],
        "path_length": float(np.sum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))),
        "solver_objective": record["solver"]["objective"],
        "solver_iterations": record["solver"]["iterations"],
        **_metric_values(record),
    }
    _append(files.samples, SAMPLE_COLUMNS, [summary])  # written last: marks the sample complete


def _persist_failure(files: DatasetFiles, record: dict[str, Any], cfg: GenerationConfig) -> None:
    _persist_label(files, record, "")
    path_xy = record["path_xy"]
    _append(files.failure_paths, FAILURE_PATH_COLUMNS, [
        {"attempt": record["attempt"], "k": k, "x_d": path_xy[k, 0], "y_d": path_xy[k, 1]}
        for k in range(len(path_xy))
    ])
    solver = record["solver"]
    reason = "validation_failed" if record["kind"] == "validation_failure" else solver.get("reason", "")
    _append(files.failures, FAILURE_COLUMNS, [{
        "attempt": record["attempt"], "path_family": record["path_family"], "kind": record["kind"],
        "reason": reason, "solver_message": solver.get("message", ""),
        **_start_goal_values(record, cfg.robot.l1), **_metric_values(record),
    }])


def generate_dataset(output: Path, cfg: GenerationConfig, workers: int = 1) -> None:
    """Generate ``cfg.samples`` accepted examples; an interrupted run resumes where it stopped."""
    files = DatasetFiles(output)
    _check_config(files, cfg)
    accepted, previous_attempt = _recover(files)
    if accepted:
        print(f"resuming: {accepted} accepted samples, last attempt {previous_attempt}", flush=True)
    attempts_this_run = 0
    max_attempts = (cfg.max_attempts if cfg.max_attempts is not None
                    else max(100, 2 * (cfg.samples - accepted)))

    workers = max(1, workers)
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while accepted < cfg.samples and attempts_this_run < max_attempts:
            batch_size = min(2 * workers, max_attempts - attempts_this_run)
            attempt_ids = list(range(previous_attempt + attempts_this_run + 1,
                                     previous_attempt + attempts_this_run + batch_size + 1))
            attempts_this_run += batch_size
            records = (executor.map(generate_candidate, attempt_ids, [cfg] * batch_size)
                       if executor else (generate_candidate(a, cfg) for a in attempt_ids))
            for record in records:
                if accepted >= cfg.samples:
                    break
                if record["kind"] == "accepted":
                    accepted += 1
                    _persist_accepted(files, record, accepted, cfg)
                    print(f"accepted {accepted}/{cfg.samples} (attempt {record['attempt']}, "
                          f"{record['path_family']})", flush=True)
                else:
                    _persist_failure(files, record, cfg)
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)

    if accepted < cfg.samples:
        raise RuntimeError(f"Only generated {accepted}/{cfg.samples} examples after "
                           f"{attempts_this_run} new attempts. Saved samples are kept; run the "
                           f"same command again (optionally with a larger --max-attempts) to resume.")


# --------------------------------------------------------------------------
# Inspection: independent re-validation of the saved CSV files
# --------------------------------------------------------------------------

def _load_config(path: Path) -> GenerationConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    robot = RobotConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.pop("robot").items()})
    weights_raw = raw.pop("weights")
    # Datasets before version 3 had no jerk term; the current default must not leak in.
    weights_raw.setdefault("jerk", 0.0)
    weights = ObjectiveWeights(**weights_raw)
    return GenerationConfig(robot=robot, weights=weights, **raw)


def _inspect_detour_labels(files: DatasetFiles, cfg: GenerationConfig, samples: list[dict[str, str]],
                           failures: list[dict[str, str]]) -> tuple[dict[str, Any], list[str]]:
    """Check the hard-task labels independently: one per attempt, consistent, and recomputable."""
    problems: list[str] = []
    labels, damaged = _read_rows(files.detour_labels, DETOUR_COLUMNS)
    if damaged:
        problems.append("partially written detour labels (run generate again to repair)")
    by_attempt = {r["attempt"]: r for r in labels}
    if len(by_attempt) != len(labels):
        problems.append("duplicate detour labels")
    expected = {r["attempt"] for r in samples} | {r["attempt"] for r in failures}
    if set(by_attempt) != expected:
        problems.append(f"detour labels cover {len(set(by_attempt) & expected)} of {len(expected)} attempts")
    # Recompute the direct conventional-IK verdict for every accepted sample.
    trajectories, _ = _read_rows(files.trajectories, TRAJECTORY_COLUMNS)
    paths: dict[str, list[list[float]]] = {}
    for row in trajectories:
        paths.setdefault(row["sample_id"], []).append([float(row["x_d"]), float(row["y_d"])])
    for sample in samples:
        label = by_attempt.get(sample["attempt"])
        if label is None:
            continue
        if label["category"] not in ("direct_ok", "needs_detour") or label["sample_id"] != sample["sample_id"]:
            problems.append(f"sample {sample['sample_id']}: label {label['category']} inconsistent with acceptance")
            continue
        path = np.array(paths[sample["sample_id"]])
        q_start = np.array([float(sample[c]) for c in ("start_theta1", "start_theta2", "start_l2")])
        direct_valid = validate_trajectory(resolved_rate_ik(path, q_start, cfg.robot), path, cfg, q_start)[0]
        if direct_valid != (label["direct_ik_valid"] == "True") or \
                (label["category"] == "needs_detour") == direct_valid:
            problems.append(f"sample {sample['sample_id']}: direct IK verdict does not reproduce")
    # Recompute the reachability certificate for every failed attempt.
    failure_paths, _ = _read_rows(files.failure_paths, FAILURE_PATH_COLUMNS)
    fpaths: dict[str, list[list[float]]] = {}
    for row in failure_paths:
        fpaths.setdefault(row["attempt"], []).append([float(row["x_d"]), float(row["y_d"])])
    for failure in failures:
        label = by_attempt.get(failure["attempt"])
        if label is None:
            continue
        unreachable = int((~reachable_waypoints(np.array(fpaths.get(failure["attempt"], [])), cfg.robot)).sum())
        expected_category = "unreachable_path" if unreachable else "no_solution_found"
        if label["category"] != expected_category or int(label["unreachable_waypoints"]) != unreachable:
            problems.append(f"attempt {failure['attempt']}: reachability label does not reproduce")
    counts = {c: sum(1 for r in labels if r["category"] == c)
              for c in ("direct_ok", "needs_detour", "unreachable_path", "no_solution_found")}
    reasons: dict[str, int] = {}
    for r in labels:
        if r["category"] == "needs_detour":
            reasons[r["direct_ik_failure"]] = reasons.get(r["direct_ik_failure"], 0) + 1
    solved_from: dict[str, int] = {}
    for r in labels:
        if r["solved_from"]:
            solved_from[r["solved_from"]] = solved_from.get(r["solved_from"], 0) + 1
    return {"categories": counts, "direct_ik_failure_reasons_in_needs_detour": reasons,
            "solved_from_start": solved_from}, problems


def inspect_dataset(output: Path) -> bool:
    """Re-validate every saved trajectory from the CSV files; print a JSON report; return True if clean."""
    files = DatasetFiles(output)
    if not files.config.exists():
        raise RuntimeError(f"{files.config} not found; is {output} a generated dataset?")
    cfg = _load_config(files.config)
    samples, damaged_s = _read_rows(files.samples, SAMPLE_COLUMNS)
    failures, damaged_f = _read_rows(files.failures, FAILURE_COLUMNS)
    waypoints, damaged_t = _read_rows(files.trajectories, TRAJECTORY_COLUMNS)

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in waypoints:
        grouped.setdefault(row["sample_id"], []).append(row)

    problems: list[str] = []
    if damaged_s or damaged_f or damaged_t:
        problems.append("partially written rows found (run generate again to repair)")
    worst = {name: 0.0 for name in METRIC_COLUMNS}
    families: dict[str, int] = {}
    for index, sample in enumerate(samples, start=1):
        sid = sample["sample_id"]
        families[sample["path_family"]] = families.get(sample["path_family"], 0) + 1
        rows = sorted(grouped.pop(sid, []), key=lambda r: int(r["k"]))
        if int(sid) != index:
            problems.append(f"sample {sid}: sample_id out of sequence")
        if len(rows) != int(sample["waypoints"]) or [int(r["k"]) for r in rows] != list(range(len(rows))):
            problems.append(f"sample {sid}: expected {sample['waypoints']} waypoints, found {len(rows)}")
            continue
        q = np.array([[float(r["theta1"]), float(r["theta2"]), float(r["l2"])] for r in rows])
        path_xy = np.array([[float(r["x_d"]), float(r["y_d"])] for r in rows])
        q_start = np.array([float(sample[c]) for c in ("start_theta1", "start_theta2", "start_l2")])
        final = np.array([float(sample[c]) for c in ("final_theta1", "final_theta2", "final_l2")])
        goal_xy = np.array([float(sample["goal_x"]), float(sample["goal_y"])])
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(path_xy)):
            problems.append(f"sample {sid}: non-finite values")
            continue
        valid, metrics = validate_trajectory(q, path_xy, cfg, q_start)
        if not valid:
            problems.append(f"sample {sid}: fails validation {metrics}")
        if np.max(np.abs(q[-1] - final)) > 1e-12 or np.max(np.abs(path_xy[-1] - goal_xy)) > 1e-12:
            problems.append(f"sample {sid}: summary final state / goal disagrees with trajectory")
        for name in METRIC_COLUMNS:
            worst[name] = max(worst[name], metrics[name])
    if grouped:
        problems.append(f"{len(grouped)} trajectories have no summary row")

    detour_report = None
    if cfg.difficulty != "standard":
        detour_report, detour_problems = _inspect_detour_labels(files, cfg, samples, failures)
        problems += detour_problems

    attempts = len(samples) + len(failures)
    report = {
        "location": str(output.resolve()),
        "dataset_version": cfg.dataset_version,
        "fix_goal": cfg.fix_goal,
        "accepted_samples": len(samples),
        "rejected_attempts": len(failures),
        "acceptance_rate": round(len(samples) / attempts, 4) if attempts else None,
        "path_families": families,
        "failure_reasons": {r: sum(1 for f in failures if f["reason"] == r)
                            for r in sorted({f["reason"] for f in failures})},
        "worst_metrics": worst,
        **({"difficulty": cfg.difficulty, "detour_labels": detour_report} if detour_report else {}),
        "problems": problems[:50],
        "problem_count": len(problems),
        "valid": not problems,
    }
    print(json.dumps(report, indent=2))
    return not problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "inspect"):
        command = subparsers.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
    generate = subparsers.choices["generate"]
    generate.add_argument("--samples", type=int, default=100)
    generate.add_argument("--waypoints", type=int, default=31)
    generate.add_argument("--max-attempts", type=int, default=None,
                          help="Attempt cap for this run (default: 2x the samples still missing, min 100).")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--workers", type=int, default=1,
                          help="Independent CPU solver processes (default: 1).")
    generate.add_argument("--fix-goal", action="store_true",
                          help="Fix the final configuration instead of letting the optimiser choose it.")
    generate.add_argument("--difficulty", choices=tuple(_DIFFICULTY), default="standard",
                          help="hard: tasks for detour planning, labelled in detour_labels.csv.")

    args = parser.parse_args()
    if args.command == "inspect":
        sys.exit(0 if inspect_dataset(args.output) else 1)
    if args.waypoints < 3:
        parser.error("--waypoints must be at least 3")
    generate_dataset(args.output, GenerationConfig(samples=args.samples, waypoints=args.waypoints,
                                                    max_attempts=args.max_attempts, seed=args.seed,
                                                    fix_goal=args.fix_goal, difficulty=args.difficulty),
                     workers=args.workers)


if __name__ == "__main__":
    main()
