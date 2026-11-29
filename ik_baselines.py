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
python3 ik_baselines.py compare --model results/jerk20k_theta1 --data data/generated_v3 \
    --tasks data/generated_hard --infeasible --workers 14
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

# The IK itself lives in data_generator.py (it also labels the hard dataset).
resolved_rate_ik = dg.resolved_rate_ik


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
    sample_id, path, q_start, label_cost, cfg, tag = job
    rows = []
    for method, gain in (("pinv", 0.0), ("pinv_null", 0.05)):
        started = time.perf_counter()
        q = resolved_rate_ik(path, q_start, cfg.robot, null_space_gain=gain)
        seconds = time.perf_counter() - started
        rows.append({"method": method, "sample_id": sample_id, "tag": tag, "seconds": seconds,
                     **trajectory_metrics(q, path, q_start, cfg, label_cost)})
    started = time.perf_counter()
    q, _ = tm.refine_with_fallback(path, q_start, None, cfg)  # optimiser from the IK warm start
    rows.append({"method": "optimiser_ik", "sample_id": sample_id, "tag": tag,
                 "seconds": time.perf_counter() - started,
                 **trajectory_metrics(q, path, q_start, cfg, label_cost)})
    return rows


def _hybrid_job(job: tuple) -> list[dict[str, Any]]:
    sample_id, path, q_start, label_cost, cfg, tag, proposal, proposal_seconds = job
    started = time.perf_counter()
    q, info = tm.refine_with_fallback(path, q_start, proposal, cfg)
    return [{"method": "nn_raw", "sample_id": sample_id, "tag": tag, "seconds": proposal_seconds,
             **trajectory_metrics(proposal, path, q_start, cfg, label_cost)},
            {"method": "hybrid", "sample_id": sample_id, "tag": tag,
             "seconds": time.perf_counter() - started + proposal_seconds, "fallback_used": info["fallback_used"],
             **trajectory_metrics(q, path, q_start, cfg, label_cost)}]


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

METHOD_LABELS = {
    "nn_raw": "NN proposal alone (no optimiser)",
    "pinv": "Conventional IK: pseudo-inverse",
    "pinv_null": "Conventional IK: pseudo-inverse + null space",
    "optimiser_ik": "Optimiser from IK start",
    "hybrid": "Hybrid: NN + optimiser",
}


def summarise(rows: list[dict[str, Any]], subsets: list[str]) -> list[dict[str, Any]]:
    summary = []
    for subset in subsets:
        for method in METHOD_LABELS:
            sel = [r for r in rows if r["method"] == method and (subset == "all" or r["tag"] == subset)]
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


def _test_tasks(args: argparse.Namespace, data: dict[str, Any]) -> tuple[Array, dict[int, str], list[str]]:
    """Test-split indices, a subset tag per sample_id, and the subsets to report."""
    if (args.tasks / "detour_labels.csv").exists():
        # Hard tasks: the NN never saw them; split them now with the fixed split the
        # training script uses, so a later retrain is scored on the same test tasks.
        split = tm.make_split(len(data["sample_id"]), tm.TrainConfig())
        with (args.tasks / "detour_labels.csv").open(newline="", encoding="utf-8") as handle:
            category = {int(r["sample_id"]): r["category"] for r in csv.DictReader(handle) if r["sample_id"]}
        idx = np.where(split == 2)[0]
        return idx, category, ["all", "needs_detour", "direct_ok"]
    split_rows = tm.split_rows(args.model, args.tasks)
    test_ids = {int(r["sample_id"]) for r in split_rows}
    tags = {int(r["sample_id"]): "jerk_prone" if r.get("has_v2_jerk_pair") == "1" else "" for r in split_rows}
    idx = np.array([i for i, s in enumerate(data["sample_id"]) if int(s) in test_ids])
    return idx, tags, ["all", "jerk_prone"]


def _infeasible_job(job: tuple) -> dict[str, Any]:
    attempt, category, path, q_start, cfg, proposal = job
    direct = resolved_rate_ik(path, q_start, cfg.robot)
    q, info = tm.refine_with_fallback(path, q_start, proposal, cfg)
    started = time.perf_counter()
    precheck_rejects = not dg.reachable_waypoints(path, cfg.robot).all()
    return {"attempt": attempt, "category": category, "precheck_rejected": precheck_rejects,
            "precheck_seconds": time.perf_counter() - started,
            "direct_ik_valid": bool(dg.validate_trajectory(direct, path, cfg, q_start)[0]),
            "hybrid_returned_trajectory": q is not None,
            "hybrid_trajectory_valid": bool(q is not None and dg.validate_trajectory(q, path, cfg, q_start)[0]),
            "seconds": info["seconds"]}


def check_infeasible(args: argparse.Namespace, planner: Any, cfg: dg.GenerationConfig, out: Path) -> dict[str, Any]:
    """Run IK and the hybrid on every failed hard attempt.

    No method may claim a valid trajectory for a proven-unreachable path, and
    the planner must either report a task infeasible or return a trajectory
    that passes validation.
    """
    with (args.tasks / "detour_labels.csv").open(newline="", encoding="utf-8") as handle:
        labels = {r["attempt"]: r["category"] for r in csv.DictReader(handle) if not r["sample_id"]}
    with (args.tasks / "failures.csv").open(newline="", encoding="utf-8") as handle:
        starts = {r["attempt"]: np.array([float(r[c]) for c in ("start_theta1", "start_theta2", "start_l2")])
                  for r in csv.DictReader(handle)}
    paths: dict[str, list[list[float]]] = {}
    with (args.tasks / "failure_paths.csv").open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            paths.setdefault(r["attempt"], []).append([float(r["x_d"]), float(r["y_d"])])
    attempts = sorted(labels, key=int)
    q_start = np.array([starts[a] for a in attempts])
    path = np.array([paths[a] for a in attempts])
    proposals = planner.propose(q_start, path)
    jobs = [(int(a), labels[a], path[k], q_start[k], cfg, proposals[k]) for k, a in enumerate(attempts)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_infeasible_job, jobs, chunksize=4))
    tm._write_csv(out / "infeasible_tasks.csv", rows)
    report: dict[str, Any] = {}
    for category in ("unreachable_path", "no_solution_found"):
        sel = [r for r in rows if r["category"] == category]
        report[category] = {
            "tasks": len(sel),
            "direct_ik_valid": sum(r["direct_ik_valid"] for r in sel),
            "hybrid_found_valid_trajectory": sum(r["hybrid_trajectory_valid"] for r in sel),
            "hybrid_returned_invalid": sum(r["hybrid_returned_trajectory"] and not r["hybrid_trajectory_valid"]
                                           for r in sel),
            "hybrid_reported_infeasible": sum(not r["hybrid_returned_trajectory"] for r in sel),
            "median_seconds_to_report": float(np.median([r["seconds"] for r in sel])) if sel else None,
            "precheck_rejected": sum(r["precheck_rejected"] for r in sel),
            "precheck_median_ms": 1000 * float(np.median([r["precheck_seconds"] for r in sel])) if sel else None,
        }
    unreachable = report["unreachable_path"]
    report["consistent"] = (unreachable["direct_ik_valid"] == 0
                            and unreachable["hybrid_found_valid_trajectory"] == 0
                            and all(v["hybrid_returned_invalid"] == 0 for v in report.values()
                                    if isinstance(v, dict)))
    return report


def compare(args: argparse.Namespace) -> bool:
    from planner import Planner
    args.tasks = args.tasks or args.data
    data = tm.load_dataset(args.tasks)
    cfg = dg._load_config(args.tasks / "config.json")
    idx, tags, subsets = _test_tasks(args, data)
    if args.limit:
        idx = idx[:args.limit]
    label_cost = [dg.trajectory_cost(data["q"][i], cfg.robot, cfg.weights) for i in idx]
    base = [(int(data["sample_id"][i]), data["path"][i], data["q"][i, 0], label_cost[k], cfg,
             tags.get(int(data["sample_id"][i]), "")) for k, i in enumerate(idx)]
    counts = {s: sum(b[5] == s for b in base) for s in subsets if s != "all"}
    print(f"comparing methods on {len(idx)} test tasks from {args.tasks} {counts} ...", flush=True)

    planner = Planner(args.model, "with", None, args.data / "config.json")
    started = time.perf_counter()
    proposals = planner.propose(data["q"][idx, 0], data["path"][idx])
    proposal_seconds = (time.perf_counter() - started) / len(idx)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for chunk in pool.map(_ik_job, base, chunksize=8):
            rows += chunk
        for chunk in pool.map(_hybrid_job, [(*b, proposals[k], proposal_seconds) for k, b in enumerate(base)],
                              chunksize=8):
            rows += chunk
    default_name = "ik_baseline_comparison" if args.tasks == args.data else f"comparison_{args.tasks.name}"
    out = args.output or Path("results") / f"{args.model.name}_{default_name}"  # never inside the model folder
    out.mkdir(parents=True, exist_ok=True)
    tm._write_csv(out / "comparison_per_task.csv", rows)
    summary = summarise(rows, subsets)
    tm._write_csv(out / "comparison_summary.csv", summary)
    meta: dict[str, Any] = {"hybrid_model": f"with_seed{planner.seed}", "model_trained_on": str(args.data),
                            "tasks": str(args.tasks), "test_tasks": len(idx), "subset_counts": counts,
                            "pinv_null_gain": 0.05, "condition_weight": 0.1}
    for subset in subsets:
        print(f"\n=== {subset} test tasks ===")
        print(f"{'method':46s} {'valid':>6s} {'bounds':>6s} {'acc ok':>6s} {'cost':>7s} {'p95':>8s} "
              f"{'kappa':>6s} {'acc/lim':>7s} {'jerk':>7s} {'ms':>7s}")
        for s in summary:
            if s["subset"] == subset:
                print(f"{METHOD_LABELS[s['method']]:46s} {s['valid']:6.1%} {s['within_bounds']:6.1%} "
                      f"{s['within_acceleration']:6.1%} {s['cost_ratio_median']:7.3f} {s['cost_ratio_p95']:8.3f} "
                      f"{s['mean_condition_median']:6.2f} {s['start_stop_accel_median']:7.3f} "
                      f"{s['peak_jerk_median']:7.2f} {1000 * s['seconds_median']:7.1f}")
    ok = True
    if args.infeasible and (args.tasks / "detour_labels.csv").exists():
        print("\nchecking the infeasible hard attempts ...", flush=True)
        meta["infeasible_check"] = check_infeasible(args, planner, cfg, out)
        print(json.dumps(meta["infeasible_check"], indent=2))
        ok = meta["infeasible_check"]["consistent"]
    (out / "comparison_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ok


def main() -> None:
    import sys
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="conventional IK vs optimiser vs hybrid on the test split")
    c.add_argument("--model", type=Path, required=True, help="results folder with the hybrid's NN")
    c.add_argument("--data", type=Path, required=True, help="dataset the model was trained on")
    c.add_argument("--tasks", type=Path, default=None,
                   help="dataset to evaluate on (default: --data); a hard dataset is split with the fixed seed")
    c.add_argument("--infeasible", action="store_true",
                   help="hard tasks: also check every failed attempt is reported infeasible")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--limit", type=int, default=0, help="only the first N test tasks (0 = all)")
    c.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    sys.exit(0 if compare(args) else 1)


if __name__ == "__main__":
    main()
