#!/usr/bin/env python3
"""Conventional inverse-kinematics baselines and the method comparison (document.txt, objective 8).

Conventional IK solves the path one waypoint at a time, without looking at
the whole trajectory and without velocity/acceleration constraints.  Two
textbook variants of differential (resolved-rate) IK for the redundant arm:

``pinv``       weighted pseudo-inverse: at each waypoint the smallest scaled
               joint change that reaches the next path point (minimum-norm
               redundancy resolution), with Newton correction steps.
``pinv_null``  the same plus a null-space term that moves the redundant
               degree of freedom down the gradient of a secondary cost
               (joint-limit margin + Jacobian conditioning), the classic
               gradient-projection method.

Their output is validated with exactly the same checks as every other
trajectory.  The comparison command also runs the two trajectory-level
methods on the same test tasks:

``optimiser_ik``  constrained trajectory optimisation from the IK warm start
                  (the numerical-optimisation baseline; also how the labels
                  were made);
``hybrid``        planner.py: NN proposal -> optimisation -> verification,
                  with IK fallback (lambda_p = 0).

Example
-------
python3 ik_baselines.py compare --model results/jerk20k_theta1 --data data/generated_v3 --workers 14
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import data_generator as dg
import train_models as tm

Array = np.ndarray


# --------------------------------------------------------------------------
# Conventional IK
# --------------------------------------------------------------------------

def _secondary_gradient(q: Array, robot: dg.RobotConfig, condition_weight: float) -> Array:
    """Gradient of h(q) = sum(((q - mid) / half)^2) + condition_weight * kappa(q)."""
    q_min, q_max, _, _, _ = robot.arrays()
    mid, half = (q_min + q_max) / 2.0, (q_max - q_min) / 2.0
    gradient = 2.0 * (q - mid) / half ** 2
    if condition_weight:
        step = 1e-6
        offsets = np.eye(3) * step
        kappa = dg.condition_numbers(np.vstack((q + offsets, q - offsets)), robot)
        gradient = gradient + condition_weight * (kappa[:3] - kappa[3:]) / (2 * step)
    return gradient


def resolved_rate_ik(path: Array, q_start: Array, robot: dg.RobotConfig, null_space_gain: float = 0.0,
                     condition_weight: float = 0.1, newton_steps: int = 8, tolerance: float = 1e-9) -> Array:
    """Waypoint-by-waypoint differential IK with a weighted pseudo-inverse.

    Joint changes are measured in scaled coordinates (S_q), the same metric
    as the optimiser's effort term.  With ``null_space_gain`` > 0 the first
    step at each waypoint adds -gain * (I - J+ J) * grad h in the null space,
    which moves the arm along the path's redundant direction only.
    Results are clipped to the joint bounds (clipping can cost tracking
    accuracy; the validator reports it).
    """
    q_min, q_max, _, _, scale = robot.arrays()
    trajectory = np.empty((len(path), 3))
    trajectory[0] = q = np.asarray(q_start, dtype=float).copy()
    for k in range(1, len(path)):
        for step in range(newton_steps):
            error = path[k] - dg.forward_kinematics(q, robot.l1)
            if step > 0 and np.linalg.norm(error) < tolerance:
                break
            j_scaled = dg.jacobian(q, robot.l1) * scale          # J S_q
            pinv = np.linalg.pinv(j_scaled)
            du = pinv @ error
            if null_space_gain and step == 0:
                projector = np.eye(3) - pinv @ j_scaled
                du = du - null_space_gain * projector @ (scale * _secondary_gradient(q, robot, condition_weight))
            q = np.clip(q + scale * du, q_min, q_max)
        trajectory[k] = q
    return trajectory


# --------------------------------------------------------------------------
# Common metrics
# --------------------------------------------------------------------------

def trajectory_metrics(q: Array | None, path: Array, q_start: Array, cfg: dg.GenerationConfig,
                       label_cost: float) -> dict[str, Any]:
    """Identical checks for every method's trajectory."""
    if q is None:
        return {"produced": False, "valid": False}
    valid, metrics = dg.validate_trajectory(q, path, cfg, q_start)
    kappa = dg.condition_numbers(q, cfg.robot)
    scale = np.asarray(cfg.robot.q_scale)
    return {
        "produced": True, "valid": bool(valid),
        "tracking_error_mm": 1000 * metrics["max_tracking_error"],
        "within_bounds": metrics["max_bound_violation"] <= cfg.constraint_tolerance,
        "within_velocity": metrics["max_velocity_violation"] <= cfg.constraint_tolerance,
        "within_acceleration": metrics["max_acceleration_violation"] <= cfg.constraint_tolerance,
        "cost_ratio": dg.trajectory_cost(q, cfg.robot, cfg.weights) / label_cost,
        "joint_motion": float(np.sum(np.linalg.norm(np.diff(q, axis=0) * scale, axis=1))),
        "mean_condition": float(kappa.mean()), "max_condition": float(kappa.max()),
        "start_stop_accel_ratio": metrics["max_boundary_acceleration_ratio"],
        "peak_jerk": float(np.abs(dg.rest_jerks(q, cfg.robot.dt)).max()),
    }


def _ik_job(job: tuple) -> list[dict[str, Any]]:
    sample_id, path, q_start, label_cost, cfg, jerk_prone = job
    rows = []
    for method, gain in (("pinv", 0.0), ("pinv_null", 0.05)):
        started = time.perf_counter()
        q = resolved_rate_ik(path, q_start, cfg.robot, null_space_gain=gain)
        seconds = time.perf_counter() - started
        rows.append({"method": method, "sample_id": sample_id, "jerk_prone": jerk_prone, "seconds": seconds,
                     **trajectory_metrics(q, path, q_start, cfg, label_cost)})
    started = time.perf_counter()
    q, _ = tm.refine_with_fallback(path, q_start, None, cfg)  # optimiser from the IK warm start
    rows.append({"method": "optimiser_ik", "sample_id": sample_id, "jerk_prone": jerk_prone,
                 "seconds": time.perf_counter() - started,
                 **trajectory_metrics(q, path, q_start, cfg, label_cost)})
    return rows


def _hybrid_job(job: tuple) -> dict[str, Any]:
    sample_id, path, q_start, label_cost, cfg, jerk_prone, proposal, proposal_seconds = job
    started = time.perf_counter()
    q, info = tm.refine_with_fallback(path, q_start, proposal, cfg)
    return {"method": "hybrid", "sample_id": sample_id, "jerk_prone": jerk_prone,
            "seconds": time.perf_counter() - started + proposal_seconds, "fallback_used": info["fallback_used"],
            **trajectory_metrics(q, path, q_start, cfg, label_cost)}


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

METHOD_LABELS = {
    "pinv": "Conventional IK: pseudo-inverse",
    "pinv_null": "Conventional IK: pseudo-inverse + null space",
    "optimiser_ik": "Optimiser from IK start",
    "hybrid": "Hybrid: NN + optimiser",
}


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for subset in ("all", "jerk_prone"):
        for method in METHOD_LABELS:
            sel = [r for r in rows if r["method"] == method and (subset == "all" or r["jerk_prone"])]
            if not sel:
                continue
            made = [r for r in sel if r["produced"]]
            med = lambda key, rs=made: float(np.median([r[key] for r in rs])) if rs else float("nan")
            summary.append({
                "subset": subset, "method": method, "tasks": len(sel),
                "valid": float(np.mean([r["valid"] for r in sel])),
                "within_bounds": float(np.mean([r.get("within_bounds", False) for r in sel])),
                "within_velocity": float(np.mean([r.get("within_velocity", False) for r in sel])),
                "within_acceleration": float(np.mean([r.get("within_acceleration", False) for r in sel])),
                "tracking_error_mm_max": float(np.max([r["tracking_error_mm"] for r in made])) if made else float("nan"),
                "cost_ratio_median": med("cost_ratio"),
                "cost_ratio_p95": float(np.percentile([r["cost_ratio"] for r in made], 95)) if made else float("nan"),
                "joint_motion_median": med("joint_motion"),
                "mean_condition_median": med("mean_condition"),
                "max_condition_p95": float(np.percentile([r["max_condition"] for r in made], 95)) if made else float("nan"),
                "start_stop_accel_median": med("start_stop_accel_ratio"),
                "start_stop_over_limit": float(np.mean([r["start_stop_accel_ratio"] > 1 + 1e-6 for r in made])),
                "peak_jerk_median": med("peak_jerk"),
                "seconds_median": float(np.median([r["seconds"] for r in sel])),
            })
    return summary


def compare(args: argparse.Namespace) -> bool:
    from planner import Planner
    data = tm.load_dataset(args.data)
    cfg = dg._load_config(args.data / "config.json")
    with (args.model / "split.csv").open(newline="", encoding="utf-8") as handle:
        split_rows = [r for r in csv.DictReader(handle) if r["split"] == "test"]
    test_ids = {int(r["sample_id"]) for r in split_rows}
    jerk_prone = {int(r["sample_id"]) for r in split_rows if r.get("has_v2_jerk_pair") == "1"}
    idx = np.array([i for i, s in enumerate(data["sample_id"]) if int(s) in test_ids])
    if args.limit:
        idx = idx[:args.limit]
    label_cost = [dg.trajectory_cost(data["q"][i], cfg.robot, cfg.weights) for i in idx]
    base = [(int(data["sample_id"][i]), data["path"][i], data["q"][i, 0], label_cost[k], cfg,
             int(data["sample_id"][i]) in jerk_prone) for k, i in enumerate(idx)]
    print(f"comparing methods on {len(idx)} test tasks ({sum(b[5] for b in base)} jerk-prone) ...", flush=True)

    planner = Planner(args.model, "with", None, args.data / "config.json")
    started = time.perf_counter()
    proposals = planner.propose(data["q"][idx, 0], data["path"][idx])
    proposal_seconds = (time.perf_counter() - started) / len(idx)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for chunk in pool.map(_ik_job, base, chunksize=8):
            rows += chunk
        rows += list(pool.map(_hybrid_job, [(*b, proposals[k], proposal_seconds) for k, b in enumerate(base)],
                              chunksize=8))
    out = args.output or args.model / "ik_baseline_comparison"
    out.mkdir(parents=True, exist_ok=True)
    tm._write_csv(out / "comparison_per_task.csv", rows)
    summary = summarise(rows)
    tm._write_csv(out / "comparison_summary.csv", summary)
    (out / "comparison_meta.json").write_text(json.dumps({
        "hybrid_model": f"with_seed{planner.seed}", "test_tasks": len(idx),
        "pinv_null_gain": 0.05, "condition_weight": 0.1}, indent=2), encoding="utf-8")
    for subset in ("all", "jerk_prone"):
        print(f"\n=== {subset} test tasks ===")
        print(f"{'method':46s} {'valid':>6s} {'acc ok':>6s} {'vel ok':>6s} {'cost':>7s} {'p95':>7s} "
              f"{'kappa':>6s} {'acc/lim':>7s} {'jerk':>7s} {'ms':>7s}")
        for s in summary:
            if s["subset"] == subset:
                print(f"{METHOD_LABELS[s['method']]:46s} {s['valid']:6.1%} {s['within_acceleration']:6.1%} "
                      f"{s['within_velocity']:6.1%} {s['cost_ratio_median']:7.3f} {s['cost_ratio_p95']:7.3f} "
                      f"{s['mean_condition_median']:6.2f} {s['start_stop_accel_median']:7.3f} "
                      f"{s['peak_jerk_median']:7.2f} {1000 * s['seconds_median']:7.1f}")
    return True


def main() -> None:
    import sys
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="conventional IK vs optimiser vs hybrid on the test split")
    c.add_argument("--model", type=Path, required=True, help="results folder with the hybrid's NN")
    c.add_argument("--data", type=Path, required=True)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--limit", type=int, default=0, help="only the first N test tasks (0 = all)")
    c.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    sys.exit(0 if compare(args) else 1)


if __name__ == "__main__":
    main()
