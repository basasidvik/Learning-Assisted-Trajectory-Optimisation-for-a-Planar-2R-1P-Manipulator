#!/usr/bin/env python3
"""Generate labelled, constrained trajectories for a planar 2R--1P arm.

The generator is intentionally solver-first: it samples a scenario, creates a
Cartesian path, and labels it only when a constrained optimiser and an
independent validator agree that the trajectory is feasible.  The saved
trajectories are suitable labels for a pointwise or sequence NN proposal
model; they are not NN outputs themselves.

Examples
--------
python3 data_generator.py generate --output data/generated --samples 500
python3 data_generator.py inspect --output data/generated

Dependencies: numpy, scipy
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, least_squares, minimize


Array = np.ndarray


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
    conditioning: float = 0.004
    limits: float = 0.01
    condition_target: float = 3.0


@dataclass
class GenerationConfig:
    samples: int = 100
    waypoints: int = 31
    max_attempts: int = 2000
    seed: int = 7
    solver_maxiter: int = 500
    tracking_tolerance: float = 1e-5
    constraint_tolerance: float = 2e-5
    robot: RobotConfig = field(default_factory=RobotConfig)
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)


def forward_kinematics(q: Array, l1: float) -> Array:
    """Return XY position(s) for q shaped (..., 3)."""
    q = np.asarray(q, dtype=float)
    phi = q[..., 0] + q[..., 1]
    return np.stack((
        l1 * np.cos(q[..., 0]) + q[..., 2] * np.cos(phi),
        l1 * np.sin(q[..., 0]) + q[..., 2] * np.sin(phi),
    ), axis=-1)


def jacobian(q: Array, l1: float) -> Array:
    """Analytical 2 x 3 position Jacobian."""
    t1, t2, l2 = np.asarray(q, dtype=float)
    phi = t1 + t2
    return np.array([
        [-l1 * np.sin(t1) - l2 * np.sin(phi), -l2 * np.sin(phi), np.cos(phi)],
        [l1 * np.cos(t1) + l2 * np.cos(phi), l2 * np.cos(phi), np.sin(phi)],
    ])


def conditioning(q: Array, robot: RobotConfig) -> float:
    """Condition number of the scaled task Jacobian."""
    _, _, _, _, scale = robot.arrays()
    singular_values = np.linalg.svd(jacobian(q, robot.l1) @ np.diag(scale), compute_uv=False)
    return float(singular_values[0] / max(singular_values[-1], 1e-12))


def _sample_endpoints(rng: np.random.Generator, robot: RobotConfig) -> tuple[Array, Array]:
    """Sample nearby interior configurations so finite motion limits are realistic."""
    q_min, q_max, _, _, _ = robot.arrays()
    margin = 0.12 * (q_max - q_min)
    start = rng.uniform(q_min + margin, q_max - margin)
    max_delta = np.array([0.85, 0.95, 0.18])
    goal = np.clip(start + rng.uniform(-max_delta, max_delta), q_min + margin, q_max - margin)
    return start, goal


def make_cartesian_path(start_xy: Array, goal_xy: Array, n: int, rng: np.random.Generator) -> tuple[Array, str]:
    """Create line, arc-like Bezier, or sinusoidal paths with fixed endpoints."""
    t = np.linspace(0.0, 1.0, n)
    chord = goal_xy - start_xy
    length = float(np.linalg.norm(chord))
    if length < 1e-9:
        return np.repeat(start_xy[None, :], n, axis=0), "stationary"
    normal = np.array([-chord[1], chord[0]]) / length
    family = rng.choice(["line", "bezier", "sine"], p=[0.35, 0.35, 0.30]).item()
    line = start_xy[None, :] + t[:, None] * chord
    maximum_amplitude = min(0.25, 0.55 * length)
    # Short endpoint moves still need a valid, proportionally small curve.
    amplitude = rng.uniform(0.15 * maximum_amplitude, maximum_amplitude) * rng.choice([-1.0, 1.0])
    if family == "line":
        return line, family
    if family == "sine":
        return line + (amplitude * np.sin(np.pi * t))[:, None] * normal, family
    # Cubic Bezier, with two equal lateral control offsets. Endpoints are exact.
    control_1 = start_xy + chord / 3.0 + amplitude * normal
    control_2 = start_xy + 2.0 * chord / 3.0 + amplitude * normal
    path = ((1 - t) ** 3)[:, None] * start_xy
    path += (3 * (1 - t) ** 2 * t)[:, None] * control_1
    path += (3 * (1 - t) * t ** 2)[:, None] * control_2
    path += (t ** 3)[:, None] * goal_xy
    return path, family


def _project_waypoints(path_xy: Array, q_start: Array, q_goal: Array, robot: RobotConfig) -> Array | None:
    """Build a tracking-feasible warm start by projecting each waypoint to IK."""
    q_min, q_max, _, _, scale = robot.arrays()
    n = len(path_xy)
    guess = np.linspace(q_start, q_goal, n)
    result = np.empty((n, 3), dtype=float)
    result[0], result[-1] = q_start, q_goal
    for k in range(1, n - 1):
        target, reference = path_xy[k], guess[k]

        def residual(q: Array) -> Array:
            # Position is strongly prioritised; the second term picks a continuous branch.
            return np.r_[30.0 * (forward_kinematics(q, robot.l1) - target), 0.03 * (q - reference) * scale]

        fit = least_squares(residual, reference, bounds=(q_min, q_max), max_nfev=160)
        if np.linalg.norm(forward_kinematics(fit.x, robot.l1) - target) > 3e-5:
            return None
        result[k] = fit.x
    return result


def _objective(flat_q: Array, n: int, robot: RobotConfig, weights: ObjectiveWeights) -> float:
    q = flat_q.reshape(n, 3)
    _, _, _, _, scale = robot.arrays()
    dq = np.diff(q, axis=0) * scale
    d2q = (q[2:] - 2.0 * q[1:-1] + q[:-2]) * scale
    effort = float(np.sum(dq * dq))
    smoothness = float(np.sum(d2q * d2q))
    condition_penalty = sum(max(0.0, conditioning(qk, robot) - weights.condition_target) ** 2 for qk in q)
    q_min, q_max, _, _, _ = robot.arrays()
    midpoint, half_range = (q_min + q_max) / 2.0, (q_max - q_min) / 2.0
    # A bounded soft penalty keeps the solver away from limits without singular barriers.
    limit_penalty = float(np.sum(((q - midpoint) / half_range) ** 8))
    return (weights.effort * effort + weights.smoothness * smoothness +
            weights.conditioning * condition_penalty + weights.limits * limit_penalty)


def solve_trajectory(path_xy: Array, q_start: Array, q_goal: Array, cfg: GenerationConfig) -> tuple[Array | None, dict[str, Any]]:
    """Solve the full constrained trajectory problem and return solver diagnostics."""
    robot, weights = cfg.robot, cfg.weights
    q_min, q_max, v_max, a_max, _ = robot.arrays()
    n = len(path_xy)
    initial = _project_waypoints(path_xy, q_start, q_goal, robot)
    if initial is None:
        return None, {"reason": "warm_start_ik_failed"}

    def equality(flat_q: Array) -> Array:
        q = flat_q.reshape(n, 3)
        # Endpoint Cartesian constraints are implied by fixed endpoint
        # configurations.  Omitting those redundant equations avoids a
        # rank-deficient SLSQP equality Jacobian.
        return np.r_[
            (forward_kinematics(q[1:-1], robot.l1) - path_xy[1:-1]).ravel(),
            q[0] - q_start,
            q[-1] - q_goal,
        ]

    def inequalities(flat_q: Array) -> Array:
        q = flat_q.reshape(n, 3)
        velocity = np.diff(q, axis=0) / robot.dt
        acceleration = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / robot.dt ** 2
        return np.r_[
            (v_max - velocity).ravel(), (v_max + velocity).ravel(),
            (a_max - acceleration).ravel(), (a_max + acceleration).ravel(),
        ]

    bounds = Bounds(np.tile(q_min, n), np.tile(q_max, n))
    result = minimize(
        _objective, initial.ravel(), args=(n, robot, weights), method="SLSQP", bounds=bounds,
        constraints=[{"type": "eq", "fun": equality}, {"type": "ineq", "fun": inequalities}],
        options={"maxiter": cfg.solver_maxiter, "ftol": 1e-9, "disp": False},
    )
    diagnostics = {
        "success": bool(result.success), "status": int(result.status), "message": str(result.message),
        "iterations": int(getattr(result, "nit", -1)), "objective": float(result.fun),
    }
    if not result.success:
        return None, diagnostics
    return result.x.reshape(n, 3), diagnostics


def validate_trajectory(q: Array, path_xy: Array, cfg: GenerationConfig) -> tuple[bool, dict[str, float]]:
    """Independent post-solve validation; never use solver success as proof of feasibility."""
    q_min, q_max, v_max, a_max, _ = cfg.robot.arrays()
    tracking_error = np.linalg.norm(forward_kinematics(q, cfg.robot.l1) - path_xy, axis=1)
    velocity = np.diff(q, axis=0) / cfg.robot.dt
    acceleration = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / cfg.robot.dt ** 2
    bound_violation = max(float(np.max(q_min - q)), float(np.max(q - q_max)), 0.0)
    velocity_violation = max(float(np.max(np.abs(velocity) - v_max)), 0.0)
    acceleration_violation = max(float(np.max(np.abs(acceleration) - a_max)), 0.0)
    condition_numbers = np.array([conditioning(qk, cfg.robot) for qk in q])
    metrics = {
        "max_tracking_error": float(np.max(tracking_error)),
        "max_bound_violation": bound_violation,
        "max_velocity_violation": velocity_violation,
        "max_acceleration_violation": acceleration_violation,
        "max_condition_number": float(np.max(condition_numbers)),
        "mean_condition_number": float(np.mean(condition_numbers)),
    }
    feasible = (metrics["max_tracking_error"] <= cfg.tracking_tolerance and
                bound_violation <= cfg.constraint_tolerance and
                velocity_violation <= cfg.constraint_tolerance and
                acceleration_violation <= cfg.constraint_tolerance)
    return feasible, metrics


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def _largest_recorded_attempt(*records: Path) -> int:
    """Return the largest attempt id already present in JSONL audit files."""
    largest = 0
    for record_file in records:
        if not record_file.exists():
            continue
        for line in record_file.read_text(encoding="utf-8").splitlines():
            try:
                largest = max(largest, int(json.loads(line).get("attempt", 0)))
            except (ValueError, json.JSONDecodeError):
                # A partially written audit line must not stop a resumable run.
                continue
    return largest


def generate_dataset(output: Path, cfg: GenerationConfig) -> None:
    """Generate ``cfg.samples`` accepted examples; existing examples are preserved."""
    accepted_dir, rejected_dir = output / "accepted", output / "rejected"
    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    existing = sorted(accepted_dir.glob("trajectory_*.npz"))
    manifest = output / "manifest.jsonl"
    failures = output / "failures.jsonl"
    accepted = len(existing)
    previous_attempt = _largest_recorded_attempt(manifest, failures)
    attempts_this_run = 0

    while accepted < cfg.samples and attempts_this_run < cfg.max_attempts:
        attempts_this_run += 1
        attempt = previous_attempt + attempts_this_run
        # Per-attempt seeding makes runs reproducible and avoids duplicates on resume.
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, attempt]))
        q_start, q_goal = _sample_endpoints(rng, cfg.robot)
        path_xy, path_family = make_cartesian_path(
            forward_kinematics(q_start, cfg.robot.l1), forward_kinematics(q_goal, cfg.robot.l1),
            cfg.waypoints, rng,
        )
        q, solver = solve_trajectory(path_xy, q_start, q_goal, cfg)
        if q is None:
            record = {"attempt": attempt, "path_family": path_family, "solver": solver}
            with failures.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=_json_default) + "\n")
            continue
        valid, metrics = validate_trajectory(q, path_xy, cfg)
        if not valid:
            record = {"attempt": attempt, "path_family": path_family, "solver": solver, "metrics": metrics}
            with failures.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=_json_default) + "\n")
            continue

        accepted += 1
        metadata = {"index": accepted, "attempt": attempt, "path_family": path_family,
                    "solver": solver, "metrics": metrics, "robot": asdict(cfg.robot)}
        filename = accepted_dir / f"trajectory_{accepted:06d}.npz"
        np.savez_compressed(filename, path_xy=path_xy, q_trajectory=q, q_start=q_start,
                            q_goal=q_goal, metadata=json.dumps(metadata, default=_json_default))
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metadata, default=_json_default) + "\n")
        print(f"accepted {accepted}/{cfg.samples}: {filename.name} ({path_family})", flush=True)

    if accepted < cfg.samples:
        raise RuntimeError(f"Only generated {accepted}/{cfg.samples} examples after "
                           f"{attempts_this_run} new attempts.")


def inspect_dataset(output: Path) -> None:
    examples = sorted((output / "accepted").glob("trajectory_*.npz"))
    failures = output / "failures.jsonl"
    failed_count = len(failures.read_text(encoding="utf-8").splitlines()) if failures.exists() else 0
    print(json.dumps({"accepted_examples": len(examples), "rejected_attempts": failed_count,
                      "location": str(output.resolve())}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "inspect"):
        command = subparsers.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
    generate = subparsers.choices["generate"]
    generate.add_argument("--samples", type=int, default=100)
    generate.add_argument("--waypoints", type=int, default=31)
    generate.add_argument("--max-attempts", type=int, default=2000)
    generate.add_argument("--seed", type=int, default=7)

    args = parser.parse_args()
    if args.command == "inspect":
        inspect_dataset(args.output)
        return
    if args.waypoints < 3:
        parser.error("--waypoints must be at least 3")
    generate_dataset(args.output, GenerationConfig(samples=args.samples, waypoints=args.waypoints,
                                                    max_attempts=args.max_attempts, seed=args.seed))


if __name__ == "__main__":
    main()
