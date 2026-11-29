#!/usr/bin/env python3
"""Trajectory planner for the 2R--1P arm: NN proposal -> optimisation -> verification.

This is the pipeline from document.txt, with the main model chosen by the
20k comparison (theta1-only network trained with the v2 jerk pairs):

1. The NN proposes theta1 at every waypoint; theta2 and l2 are completed
   exactly from the Cartesian path, so the proposal lies on the path.
2. The constrained optimiser refines the proposal (same objective and hard
   constraints as the training data).
3. An independent validator checks the result.
4. If refinement from the NN proposal fails, the planner retries from the
   IK warm start.  If that fails too, the task is reported infeasible; the
   NN proposal is never returned as a valid trajectory.

Commands
--------
plan       plan one task: start configuration + a CSV of path points.
evaluate   run the planner on every test task of the model's split and
           report validity, fallback use, infeasible tasks and timing.

Examples
--------
python3 planner.py plan --model results/jerk20k_theta1 --start 0.3 -0.8 0.35 \\
    --path my_path.csv --output my_trajectory.csv
python3 planner.py evaluate --model results/jerk20k_theta1 --data data/generated_v3 --workers 14

The path CSV needs columns x_d, y_d with one row per waypoint (the number of
waypoints the model was trained on, 31 by default; time step dt from the
generator config).  The first point must equal the start configuration's
end-effector position.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import data_generator as dg
import train_models as tm

Array = np.ndarray
STAT_KEYS = ("x_mean", "x_std", "y_mean", "y_std", "scale")


@dataclass
class PlanResult:
    trajectory: Array | None            # (n, 3) feasible trajectory, or None if infeasible
    proposal: Array | None              # (n, 3) raw NN proposal (diagnostics only); None if pre-check rejected
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.trajectory is not None


def feasibility_precheck(path: Array, robot: dg.RobotConfig) -> dict[str, Any]:
    """Exact geometric feasibility check, run before any solving (~2 ms).

    A task is infeasible for certain if any waypoint lies outside the reachable
    workspace within the joint limits.  The check never rejects a feasible
    task (0 false rejects on all 30,000 v3 and hard samples) and catches every
    unreachable path; tasks that pass may still turn out infeasible for
    velocity/acceleration reasons, which only the optimiser can decide.
    """
    started = time.perf_counter()
    reachable = dg.reachable_waypoints(np.asarray(path, dtype=float), robot)
    return {"possibly_feasible": bool(reachable.all()),
            "unreachable_waypoints": [int(k) for k in np.where(~reachable)[0]],
            "seconds": time.perf_counter() - started}


def solve_with_tolerance(path: Array, q_start: Array, gen_cfg: dg.GenerationConfig, tolerance: float,
                         proposal: Array | None = None, proposal_weight: float = 0.0) -> tuple[Array | None, dict]:
    """Plan with a permitted Cartesian deviation epsilon_p = ``tolerance`` (metres).

    1. Exact geometry: if some waypoint is farther than epsilon_p from the
       reachable workspace, no trajectory can be within the tolerance:
       infeasible for certain (milliseconds, no solving).
    2. If the path is fully reachable, plan it exactly first (NN proposal ->
       refinement -> IK fallback); exact tracking is preferred.
    3. Otherwise (or if exact planning fails) solve with ||p(q_k) - p_d,k|| <= epsilon_p,
       starting from the projection of every waypoint onto the workspace.
    The result is validated with tracking tolerance epsilon_p; info reports
    whether it is exact or approximate and the largest deviation.
    """
    from dataclasses import replace
    started = time.perf_counter()
    distance = dg.workspace_distance(path, gen_cfg.robot)
    info: dict[str, Any] = {"workspace_distance_max_mm": 1000 * float(distance.max()),
                            "path_tolerance_mm": 1000 * tolerance, "fallback_used": False, "iterations": 0}
    if distance.max() > tolerance:
        info.update(source="precheck", seconds=time.perf_counter() - started,
                    infeasible_reason=f"path is {1000 * distance.max():.1f} mm outside the reachable workspace, "
                                      f"more than the permitted {1000 * tolerance:.1f} mm",
                    unreachable_waypoints=[int(k) for k in np.where(distance > tolerance)[0]])
        return None, info
    if distance.max() <= 1e-12:
        q, exact = tm.refine_with_fallback(path, q_start, proposal, gen_cfg, proposal_weight)
        info.update(fallback_used=exact["fallback_used"], iterations=exact["iterations"])
        if q is not None:
            info.update(source=exact["source"], approximate=False, max_deviation_mm=0.0,
                        seconds=time.perf_counter() - started)
            return q, info
    initial, _ = dg.workspace_projection(path, q_start, gen_cfg.robot)
    q, diagnostics = dg.solve_trajectory(path, q_start, q_start, gen_cfg, initial=initial,
                                         path_tolerance=tolerance)
    info["iterations"] += int(diagnostics.get("iterations", 0) or 0)
    tolerant_cfg = replace(gen_cfg, tracking_tolerance=tolerance + 1e-9)
    if q is not None and dg.validate_trajectory(q, path, tolerant_cfg, q_start)[0]:
        deviation = np.linalg.norm(dg.forward_kinematics(q, gen_cfg.robot.l1) - path, axis=1)
        info.update(source="tolerance", approximate=True, max_deviation_mm=1000 * float(deviation.max()),
                    seconds=time.perf_counter() - started)
        return q, info
    info.update(source="none", seconds=time.perf_counter() - started,
                infeasible_reason=f"no valid trajectory within the permitted {1000 * tolerance:.1f} mm found")
    return None, info


class Planner:
    """Loads one trained model and plans trajectories with it."""

    def __init__(self, model_dir: Path, model: str = "with", seed: int | None = None,
                 generator_config: Path | None = None, device: str | None = None,
                 proposal_weight: float = 0.0, precheck: bool = True, path_tolerance: float = 0.0) -> None:
        import torch
        self.proposal_weight = proposal_weight  # lambda_p: pull of the refinement towards the proposal
        self.precheck = precheck                # exact reachability check before solving
        self.path_tolerance = path_tolerance    # epsilon_p (m): permitted Cartesian deviation, 0 = exact
        self.model_dir = Path(model_dir)
        self.cfg = tm.TrainConfig(**json.loads((self.model_dir / "train_config.json").read_text(encoding="utf-8")))
        config_path = generator_config or self.model_dir / "generator_config.json"
        if not Path(config_path).exists():
            raise FileNotFoundError(f"{config_path} not found; pass the dataset's config.json "
                                    "(e.g. --data data/generated_v3)")
        self.gen_cfg = dg._load_config(Path(config_path))
        if seed is None:
            seed = self._best_seed(model)
        self.model_name, self.seed = model, seed
        # A packaged model (planner.py export) carries only the normalisation statistics.
        stats_file = self.model_dir / "model_stats.npz"
        with np.load(stats_file if stats_file.exists() else self.model_dir / "arrays.npz") as arrays:
            self.stats = {k: arrays[k] for k in STAT_KEYS}
        self.n_waypoints = len(self.stats["y_mean"]) // (1 if self.cfg.output_mode == "theta1" else 3) + 1
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = tm._build_model(len(self.stats["x_mean"]), tm.n_outputs(self.cfg, self.n_waypoints),
                                   self.cfg).to(self.device)
        checkpoint = self.model_dir / "models" / f"{model}_seed{seed}.pt"
        self.net.load_state_dict(torch.load(checkpoint, map_location=self.device))
        self.net.eval()

    def _best_seed(self, model: str) -> int:
        """Seed with the lowest validation score (all seeds share one config, so scores compare)."""
        with (self.model_dir / "runs.csv").open(newline="", encoding="utf-8") as handle:
            runs = [r for r in csv.DictReader(handle) if r["model"] == model]
        if not runs:
            raise RuntimeError(f"no '{model}' runs in {self.model_dir / 'runs.csv'}")
        return int(min(runs, key=lambda r: float(r["val_score"]))["seed"])

    def check_task(self, q_start: Array, path: Array) -> None:
        robot = self.gen_cfg.robot
        q_min, q_max, _, _, _ = robot.arrays()
        if path.shape != (self.n_waypoints, 2):
            raise ValueError(f"path must have shape ({self.n_waypoints}, 2), got {path.shape}")
        if np.any(q_start < q_min) or np.any(q_start > q_max):
            raise ValueError("start configuration is outside the joint limits")
        gap = float(np.linalg.norm(dg.forward_kinematics(q_start, robot.l1) - path[0]))
        if gap > self.gen_cfg.tracking_tolerance:
            raise ValueError(f"path does not start at the start configuration's position (gap {gap:.2e} m)")

    def propose(self, q_start: Array, path: Array) -> Array:
        """NN proposals for a batch: q_start (B, 3), path (B, n, 2) -> (B, n, 3)."""
        import torch
        q_start, path = np.atleast_2d(q_start), np.asarray(path)
        if path.ndim == 2:
            path = path[None]
        x = tm.features(q_start, path)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y = self.net((t(x) - t(self.stats["x_mean"])) / t(self.stats["x_std"]))
            y = (y * t(self.stats["y_std"]) + t(self.stats["y_mean"])).cpu().numpy().astype(float)
        scale = self.stats["scale"]
        if self.cfg.output_mode == "theta1":
            theta1 = q_start[:, None, 0] + y * scale[0]
            rest = tm.complete_from_theta1(theta1, path[:, 1:], self.gen_cfg.robot.l1, q_start[:, 1])
        else:
            rest = q_start[:, None, :] + y.reshape(len(x), -1, 3) * scale
        return np.concatenate((q_start[:, None, :], rest), axis=1)

    def plan(self, q_start: Array, path: Array) -> PlanResult:
        q_start, path = np.asarray(q_start, dtype=float), np.asarray(path, dtype=float)
        self.check_task(q_start, path)
        started = time.perf_counter()
        if self.path_tolerance > 0:
            reachable = dg.reachable_waypoints(path, self.gen_cfg.robot).all()
            proposal = self.propose(q_start, path)[0] if reachable else None
            q, info = solve_with_tolerance(path, q_start, self.gen_cfg, self.path_tolerance, proposal,
                                           self.proposal_weight)
            info.update(total_seconds=time.perf_counter() - started, model=f"{self.model_name}_seed{self.seed}")
            if q is not None:
                info["metrics"] = dg.validate_trajectory(q, path, self.gen_cfg, q_start)[1]
                info["cost"] = dg.trajectory_cost(q, self.gen_cfg.robot, self.gen_cfg.weights)
            return PlanResult(q, proposal, info)
        if self.precheck:
            check = feasibility_precheck(path, self.gen_cfg.robot)
            if not check["possibly_feasible"]:
                return PlanResult(None, None, {
                    "source": "precheck", "infeasible_reason": "path leaves the reachable workspace",
                    "unreachable_waypoints": check["unreachable_waypoints"],
                    "total_seconds": time.perf_counter() - started, "fallback_used": False, "iterations": 0})
        proposal = self.propose(q_start, path)[0]
        proposal_seconds = time.perf_counter() - started
        q, info = tm.refine_with_fallback(path, q_start, proposal, self.gen_cfg, self.proposal_weight)
        info.update(proposal_seconds=proposal_seconds, total_seconds=time.perf_counter() - started,
                    model=f"{self.model_name}_seed{self.seed}", proposal_weight=self.proposal_weight)
        if q is not None:
            info["metrics"] = dg.validate_trajectory(q, path, self.gen_cfg, q_start)[1]
            info["cost"] = dg.trajectory_cost(q, self.gen_cfg.robot, self.gen_cfg.weights)
        return PlanResult(q, proposal, info)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _refine_job(job: tuple) -> dict[str, Any]:
    sample_id, path, q_start, proposal, gen_cfg = job[:5]
    proposal_weight = job[5] if len(job) > 5 else 0.0
    q, info = tm.refine_with_fallback(path, q_start, proposal, gen_cfg, proposal_weight)
    row = {"sample_id": sample_id, "feasible": q is not None, "source": info["source"],
           "fallback_used": info["fallback_used"], "first_attempt_valid": info["first_attempt_valid"],
           "iterations": info["iterations"], "refine_seconds": round(info["seconds"], 4),
           "cost": dg.trajectory_cost(q, gen_cfg.robot, gen_cfg.weights) if q is not None else float("nan")}
    if q is not None:  # smoothness of the final (refined) trajectory
        metrics = dg.validate_trajectory(q, path, gen_cfg, q_start)[1]
        scale = np.asarray(gen_cfg.robot.q_scale)
        row.update(start_stop_accel_ratio=metrics["max_boundary_acceleration_ratio"],
                   peak_jerk=float(np.abs(dg.rest_jerks(q, gen_cfg.robot.dt)).max()),
                   distance_to_proposal=float(np.sqrt(np.mean(((q - proposal) * scale) ** 2))))
    return row


def _ik_job(job: tuple) -> float:
    path, q_start, gen_cfg = job
    started = time.perf_counter()
    dg.solve_trajectory(path, q_start, q_start, gen_cfg)
    return time.perf_counter() - started


def sweep(args: argparse.Namespace) -> bool:
    """Try several lambda_p values for both models on the test split; one summary row each."""
    data = tm.load_dataset(args.data)
    split_rows = tm.split_rows(args.model, args.data)
    test_ids = {int(r["sample_id"]) for r in split_rows}
    jerk_prone = {int(r["sample_id"]) for r in split_rows if r.get("has_v2_jerk_pair") == "1"}
    idx = np.array([i for i, s in enumerate(data["sample_id"]) if int(s) in test_ids])
    gen_cfg = dg._load_config(args.data / "config.json")
    label_cost = {int(data["sample_id"][i]): dg.trajectory_cost(data["q"][i], gen_cfg.robot, gen_cfg.weights)
                  for i in idx}
    summary, all_rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for which in ("without", "with"):
            planner = Planner(args.model, which, None, args.data / "config.json")
            proposals = planner.propose(data["q"][idx, 0], data["path"][idx])
            for weight in args.weights:
                print(f"{which}_seed{planner.seed}, lambda_p = {weight} ...", flush=True)
                jobs = [(int(data["sample_id"][i]), data["path"][i], data["q"][i, 0], proposals[k], gen_cfg, weight)
                        for k, i in enumerate(idx)]
                rows = list(pool.map(_refine_job, jobs, chunksize=16))
                for r in rows:
                    r.update(model=which, seed=planner.seed, proposal_weight=weight,
                             jerk_prone=r["sample_id"] in jerk_prone,
                             cost_ratio=r["cost"] / label_cost[r["sample_id"]])
                all_rows += rows
                for subset in ("all", "jerk_prone"):
                    sel = [r for r in rows if subset == "all" or r["jerk_prone"]]
                    ok = [r for r in sel if r["feasible"]]
                    ratio = np.array([r["cost_ratio"] for r in ok])
                    summary.append({
                        "model": which, "proposal_weight": weight, "subset": subset, "tasks": len(sel),
                        "feasible": np.mean([r["feasible"] for r in sel]),
                        "fallback_used": int(sum(r["fallback_used"] for r in sel)),
                        "cost_ratio_median": float(np.median(ratio)),
                        "cost_ratio_p95": float(np.percentile(ratio, 95)),
                        "cost_over_1pct": float(np.mean(ratio > 1.01)),
                        "start_stop_accel_median": float(np.median([r["start_stop_accel_ratio"] for r in ok])),
                        "peak_jerk_median": float(np.median([r["peak_jerk"] for r in ok])),
                        "distance_to_proposal_median": float(np.median([r["distance_to_proposal"] for r in ok])),
                        "iterations_median": float(np.median([r["iterations"] for r in sel])),
                        "seconds_median": float(np.median([r["refine_seconds"] for r in sel])),
                    })
    out = args.output or Path("results") / f"{args.model.name}_proposal_weight_sweep"
    out.mkdir(parents=True, exist_ok=True)
    tm._write_csv(out / "sweep_per_task.csv", all_rows)
    tm._write_csv(out / "sweep_summary.csv", summary)
    for subset in ("all", "jerk_prone"):
        print(f"\n=== {subset} test tasks ===")
        print(f"{'model':8s} {'lambda_p':>8s} {'feasible':>8s} {'fallbk':>6s} {'cost med':>9s} {'cost p95':>9s} "
              f"{'>1%':>6s} {'acc/lim':>8s} {'jerk':>7s} {'dist':>7s} {'iters':>6s} {'sec':>6s}")
        for s in summary:
            if s["subset"] == subset:
                print(f"{s['model']:8s} {s['proposal_weight']:8g} {s['feasible']:8.2%} {s['fallback_used']:6d} "
                      f"{s['cost_ratio_median']:9.4f} {s['cost_ratio_p95']:9.4f} {s['cost_over_1pct']:6.1%} "
                      f"{s['start_stop_accel_median']:8.3f} {s['peak_jerk_median']:7.2f} "
                      f"{s['distance_to_proposal_median']:7.4f} {s['iterations_median']:6.0f} {s['seconds_median']:6.3f}")
    return True


def evaluate(args: argparse.Namespace) -> bool:
    planner = Planner(args.model, args.which, args.seed, args.data / "config.json",
                      proposal_weight=args.proposal_weight)
    data = tm.load_dataset(args.data)
    test_ids = {int(r["sample_id"]) for r in tm.split_rows(args.model, args.data)}
    idx = np.array([i for i, s in enumerate(data["sample_id"]) if int(s) in test_ids])
    print(f"planner {planner.model_name}_seed{planner.seed} ({planner.cfg.output_mode}) on "
          f"{len(idx)} test tasks ...", flush=True)
    started = time.perf_counter()
    proposals = planner.propose(data["q"][idx, 0], data["path"][idx])
    proposal_seconds = (time.perf_counter() - started) / len(idx)
    jobs = [(int(data["sample_id"][i]), data["path"][i], data["q"][i, 0], proposals[k], planner.gen_cfg,
             planner.proposal_weight) for k, i in enumerate(idx)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_refine_job, jobs, chunksize=16))
        ik_seconds = list(pool.map(_ik_job, [(data["path"][i], data["q"][i, 0], planner.gen_cfg) for i in idx],
                                   chunksize=16))
    label_cost = np.array([dg.trajectory_cost(data["q"][i], planner.gen_cfg.robot, planner.gen_cfg.weights)
                           for i in idx])
    cost_ratio = np.array([r["cost"] for r in rows]) / label_cost
    feasible = np.array([r["feasible"] for r in rows])
    report = {
        "model": f"{planner.model_name}_seed{planner.seed}", "output_mode": planner.cfg.output_mode,
        "test_tasks": len(rows),
        "feasible": float(feasible.mean()),
        "valid_from_nn_start_alone": float(np.mean([r["first_attempt_valid"] for r in rows])),
        "ik_fallback_used": int(sum(r["fallback_used"] for r in rows)),
        "infeasible_reported": int((~feasible).sum()),
        "median_cost_vs_optimiser_label": float(np.nanmedian(cost_ratio)),
        "max_cost_vs_optimiser_label": float(np.nanmax(cost_ratio)),
        "median_iterations": float(np.median([r["iterations"] for r in rows])),
        "nn_proposal_seconds_per_task": proposal_seconds,
        "median_planner_seconds": float(np.median([r["refine_seconds"] for r in rows]) + proposal_seconds),
        "median_ik_only_seconds": float(np.median(ik_seconds)),
    }
    args.output = args.output or Path("results") / f"{args.model.name}_planner_eval"
    args.output.mkdir(parents=True, exist_ok=True)
    tm._write_csv(args.output / "planner_eval.csv", rows)
    (args.output / "planner_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report["infeasible_reported"] == 0


def precheck_eval(args: argparse.Namespace) -> bool:
    """Confusion table of the pre-check: every accepted sample must pass; failures by label."""
    rows: list[dict[str, Any]] = []
    for folder in args.data:
        cfg = dg._load_config(folder / "config.json")
        data = tm.load_dataset(folder)
        for i, sid in enumerate(data["sample_id"]):
            check = feasibility_precheck(data["path"][i], cfg.robot)
            rows.append({"dataset": folder.name, "id": int(sid), "truth": "feasible (solved)",
                         "precheck_pass": check["possibly_feasible"], "seconds": check["seconds"]})
        labels = {}
        if (folder / "detour_labels.csv").exists():
            with (folder / "detour_labels.csv").open(newline="", encoding="utf-8") as handle:
                labels = {r["attempt"]: r["category"] for r in csv.DictReader(handle) if not r["sample_id"]}
        paths: dict[str, list[list[float]]] = {}
        if (folder / "failure_paths.csv").exists():
            with (folder / "failure_paths.csv").open(newline="", encoding="utf-8") as handle:
                for r in csv.DictReader(handle):
                    paths.setdefault(r["attempt"], []).append([float(r["x_d"]), float(r["y_d"])])
        for attempt, path in paths.items():
            check = feasibility_precheck(np.array(path), cfg.robot)
            rows.append({"dataset": folder.name, "id": int(attempt),
                         "truth": labels.get(attempt, "failed (unlabelled)"),
                         "precheck_pass": check["possibly_feasible"], "seconds": check["seconds"]})
    args.output.mkdir(parents=True, exist_ok=True)
    tm._write_csv(args.output / "precheck_per_task.csv", rows)
    table = []
    for truth in sorted({r["truth"] for r in rows}):
        sel = [r for r in rows if r["truth"] == truth]
        table.append({"truth": truth, "tasks": len(sel), "rejected_by_precheck": sum(not r["precheck_pass"] for r in sel),
                      "passed_to_planner": sum(r["precheck_pass"] for r in sel),
                      "median_ms": 1000 * float(np.median([r["seconds"] for r in sel]))})
    tm._write_csv(args.output / "precheck_summary.csv", table)
    print(f"{'ground truth':28s} {'tasks':>7s} {'rejected':>9s} {'passed':>7s} {'ms':>6s}")
    for t in table:
        print(f"{t['truth']:28s} {t['tasks']:7d} {t['rejected_by_precheck']:9d} {t['passed_to_planner']:7d} "
              f"{t['median_ms']:6.2f}")
    false_rejects = sum(t["rejected_by_precheck"] for t in table if t["truth"] == "feasible (solved)")
    missed_unreachable = sum(t["passed_to_planner"] for t in table if t["truth"] == "unreachable_path")
    print(f"false rejects of solvable tasks: {false_rejects}; unreachable paths missed: {missed_unreachable}")
    return false_rejects == 0 and missed_unreachable == 0


def _tolerance_job(job: tuple) -> dict[str, Any]:
    attempt, category, path, q_start, cfg, tolerance = job
    q, info = solve_with_tolerance(path, q_start, cfg, tolerance)
    return {"attempt": attempt, "category": category, "tolerance_mm": 1000 * tolerance,
            "workspace_distance_max_mm": info["workspace_distance_max_mm"],
            "outcome": ("proven_infeasible" if info.get("source") == "precheck"
                        else "approximate" if q is not None and info.get("approximate")
                        else "exact" if q is not None else "not_found"),
            "max_deviation_mm": info.get("max_deviation_mm", ""), "seconds": info["seconds"]}


def tolerance_eval(args: argparse.Namespace) -> bool:
    """Plan every failed hard attempt with each permitted deviation; nothing may exceed it."""
    cfg = dg._load_config(args.data / "config.json")
    with (args.data / "detour_labels.csv").open(newline="", encoding="utf-8") as handle:
        labels = {r["attempt"]: r["category"] for r in csv.DictReader(handle) if not r["sample_id"]}
    with (args.data / "failures.csv").open(newline="", encoding="utf-8") as handle:
        starts = {r["attempt"]: np.array([float(r[c]) for c in ("start_theta1", "start_theta2", "start_l2")])
                  for r in csv.DictReader(handle)}
    paths: dict[str, list[list[float]]] = {}
    with (args.data / "failure_paths.csv").open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            paths.setdefault(r["attempt"], []).append([float(r["x_d"]), float(r["y_d"])])
    jobs = [(int(a), labels[a], np.array(paths[a]), starts[a], cfg, mm / 1000.0)
            for mm in args.tolerances for a in sorted(labels, key=int)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_tolerance_job, jobs, chunksize=4))
    args.output.mkdir(parents=True, exist_ok=True)
    tm._write_csv(args.output / "tolerance_per_task.csv", rows)
    distances = np.array([r["workspace_distance_max_mm"] for r in rows if r["tolerance_mm"] == args.tolerances[0]])
    print("how far the failed paths leave the workspace (mm): median %.1f, 75%% %.1f, 90%% %.1f, max %.1f"
          % tuple(np.percentile(distances, [50, 75, 90, 100])))
    summary, violations = [], 0
    print(f"\n{'tolerance':>9s} {'category':18s} {'tasks':>5s} {'proven inf.':>11s} {'approx.':>7s} "
          f"{'exact':>5s} {'not found':>9s} {'max dev mm':>10s} {'sec (med)':>9s}")
    for mm in args.tolerances:
        for category in ("unreachable_path", "no_solution_found"):
            sel = [r for r in rows if r["tolerance_mm"] == mm and r["category"] == category]
            count = lambda o: sum(r["outcome"] == o for r in sel)
            devs = [r["max_deviation_mm"] for r in sel if r["max_deviation_mm"] != ""]
            violations += sum(d > mm + 1e-6 for d in devs)
            row = {"tolerance_mm": mm, "category": category, "tasks": len(sel),
                   "proven_infeasible": count("proven_infeasible"), "approximate": count("approximate"),
                   "exact": count("exact"), "not_found": count("not_found"),
                   "largest_deviation_mm": max(devs) if devs else "",
                   "median_seconds": float(np.median([r["seconds"] for r in sel])) if sel else ""}
            summary.append(row)
            print(f"{mm:9g} {category:18s} {row['tasks']:5d} {row['proven_infeasible']:11d} {row['approximate']:7d} "
                  f"{row['exact']:5d} {row['not_found']:9d} "
                  f"{(f'{max(devs):.2f}' if devs else '-'):>10s} {row['median_seconds']:9.3f}")
    tm._write_csv(args.output / "tolerance_summary.csv", summary)
    print(f"\ntrajectories exceeding their permitted deviation: {violations}")
    return violations == 0


def export_model(args: argparse.Namespace) -> bool:
    """Copy the files the planner needs into a small folder that can be versioned.

    Keeps the best-validation seed of each variant, the normalisation
    statistics (instead of the full arrays.npz with every dataset), the
    configs, and split.csv (so evaluate/sweep/compare still find the test
    tasks).  The planner loads the result like any results folder.
    """
    import shutil
    source, target = args.model, args.to
    target.mkdir(parents=True, exist_ok=True)
    (target / "models").mkdir(exist_ok=True)
    with (source / "runs.csv").open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    kept = []
    for variant in sorted({r["model"] for r in runs}):
        best = min((r for r in runs if r["model"] == variant), key=lambda r: float(r["val_score"]))
        shutil.copy2(source / "models" / f"{variant}_seed{best['seed']}.pt", target / "models")
        kept.append(best)
    tm._write_csv(target / "runs.csv", kept)
    with np.load(source / "arrays.npz") as arrays:
        np.savez(target / "model_stats.npz", **{k: arrays[k] for k in STAT_KEYS})
    for name in ("train_config.json", "generator_config.json", "split.csv", "summary.csv"):
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    (target / "MODEL.md").write_text(
        f"# Packaged planner model\n\nExported from `{source.as_posix()}` by `planner.py export`.\n\n"
        "| variant | seed | best epoch | validation score |\n|---|---|---|---|\n"
        + "".join(f"| {r['model']} | {r['seed']} | {r['best_epoch']} | {float(r['val_score']):.4g} |\n" for r in kept)
        + "\nUse with `planner.py plan --model " + target.as_posix() + " ...`. `summary.csv` holds the test\n"
        "results of all seeds from training; `split.csv` the fixed train/validation/test split.\n",
        encoding="utf-8")
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"exported {len(kept)} checkpoints to {target} ({size / 1e6:.1f} MB)")
    return True


def plan_command(args: argparse.Namespace) -> bool:
    planner = Planner(args.model, args.which, args.seed, args.data / "config.json" if args.data else None,
                      proposal_weight=args.proposal_weight, precheck=not args.no_precheck,
                      path_tolerance=args.path_tolerance / 1000.0)
    with args.path.open(newline="", encoding="utf-8") as handle:
        path = np.array([[float(r["x_d"]), float(r["y_d"])] for r in csv.DictReader(handle)])
    result = planner.plan(np.array(args.start), path)
    info = {k: v for k, v in result.info.items() if k != "metrics"}
    if not result.feasible:
        print(json.dumps({"feasible": False, **info}, indent=2, default=float))
        reason = result.info.get("infeasible_reason", "the optimiser found no valid trajectory")
        print(f"No feasible trajectory: {reason}. The task is reported infeasible.")
        return False
    dt = planner.gen_cfg.robot.dt
    rows = [{"k": k, "t": k * dt, "x_d": path[k, 0], "y_d": path[k, 1], "theta1": q[0], "theta2": q[1], "l2": q[2]}
            for k, q in enumerate(result.trajectory)]
    tm._write_csv(args.output, rows)
    print(json.dumps({"feasible": True, **info, "metrics": result.info["metrics"]}, indent=2, default=float))
    print(f"trajectory written to {args.output}")
    return True


def main() -> None:
    import sys
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, required=True, help="results folder of train_models.py")
        p.add_argument("--which", default="with", choices=("with", "without"),
                       help="model variant (default: trained with the v2 jerk pairs)")
        p.add_argument("--seed", type=int, default=None, help="default: best validation seed")
        p.add_argument("--proposal-weight", type=float, default=0.0,
                       help="lambda_p: how strongly refinement stays near the NN proposal (0 = starting guess only)")
        p.add_argument("--no-precheck", action="store_true",
                       help="skip the exact reachability check before solving")
        p.add_argument("--path-tolerance", type=float, default=0.0, metavar="MM",
                       help="permitted Cartesian deviation epsilon_p in millimetres (0 = exact tracking)")
    ex = sub.add_parser("export", help="package the best checkpoints and statistics into a small folder")
    ex.add_argument("--model", type=Path, required=True)
    ex.add_argument("--to", type=Path, default=Path("trained_model"))
    te = sub.add_parser("tolerance-eval", help="plan the failed hard attempts with several path tolerances")
    te.add_argument("--data", type=Path, required=True, help="hard dataset folder")
    te.add_argument("--tolerances", type=float, nargs="+", default=[1, 5, 10, 20, 50], metavar="MM")
    te.add_argument("--workers", type=int, default=8)
    te.add_argument("--output", type=Path, default=Path("results/tolerance_eval"))
    pc = sub.add_parser("precheck-eval", help="measure the feasibility pre-check on whole datasets")
    pc.add_argument("--data", type=Path, nargs="+", required=True)
    pc.add_argument("--output", type=Path, default=Path("results/precheck_eval"))
    sw = sub.add_parser("sweep", help="compare lambda_p values for both models on the test split")
    sw.add_argument("--model", type=Path, required=True)
    sw.add_argument("--data", type=Path, required=True)
    sw.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0])
    sw.add_argument("--workers", type=int, default=8)
    sw.add_argument("--output", type=Path, default=None)
    plan = sub.choices["plan"]
    plan.add_argument("--start", type=float, nargs=3, required=True, metavar=("THETA1", "THETA2", "L2"))
    plan.add_argument("--path", type=Path, required=True, help="CSV with columns x_d, y_d")
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--data", type=Path, default=None,
                      help="dataset folder whose config.json to use, if the model folder has none")
    ev = sub.choices["evaluate"]
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    ok = {"plan": plan_command, "evaluate": evaluate, "sweep": sweep,
          "precheck-eval": precheck_eval, "tolerance-eval": tolerance_eval,
          "export": export_model}[args.command](args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
