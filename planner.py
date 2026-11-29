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


@dataclass
class PlanResult:
    trajectory: Array | None            # (n, 3) feasible trajectory, or None if infeasible
    proposal: Array                     # (n, 3) raw NN proposal (for diagnostics only)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.trajectory is not None


class Planner:
    """Loads one trained model and plans trajectories with it."""

    def __init__(self, model_dir: Path, model: str = "with", seed: int | None = None,
                 generator_config: Path | None = None, device: str | None = None) -> None:
        import torch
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
        with np.load(self.model_dir / "arrays.npz") as arrays:
            self.stats = {k: arrays[k] for k in ("x_mean", "x_std", "y_mean", "y_std", "scale")}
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
        proposal = self.propose(q_start, path)[0]
        proposal_seconds = time.perf_counter() - started
        q, info = tm.refine_with_fallback(path, q_start, proposal, self.gen_cfg)
        info.update(proposal_seconds=proposal_seconds, total_seconds=time.perf_counter() - started,
                    model=f"{self.model_name}_seed{self.seed}")
        if q is not None:
            info["metrics"] = dg.validate_trajectory(q, path, self.gen_cfg, q_start)[1]
            info["cost"] = dg.trajectory_cost(q, self.gen_cfg.robot, self.gen_cfg.weights)
        return PlanResult(q, proposal, info)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _refine_job(job: tuple) -> dict[str, Any]:
    sample_id, path, q_start, proposal, gen_cfg = job
    q, info = tm.refine_with_fallback(path, q_start, proposal, gen_cfg)
    return {"sample_id": sample_id, "feasible": q is not None, "source": info["source"],
            "fallback_used": info["fallback_used"], "first_attempt_valid": info["first_attempt_valid"],
            "iterations": info["iterations"], "refine_seconds": round(info["seconds"], 4),
            "cost": dg.trajectory_cost(q, gen_cfg.robot, gen_cfg.weights) if q is not None else float("nan")}


def _ik_job(job: tuple) -> float:
    path, q_start, gen_cfg = job
    started = time.perf_counter()
    dg.solve_trajectory(path, q_start, q_start, gen_cfg)
    return time.perf_counter() - started


def evaluate(args: argparse.Namespace) -> bool:
    planner = Planner(args.model, args.which, args.seed, args.data / "config.json")
    data = tm.load_dataset(args.data)
    with (args.model / "split.csv").open(newline="", encoding="utf-8") as handle:
        test_ids = {int(r["sample_id"]) for r in csv.DictReader(handle) if r["split"] == "test"}
    idx = np.array([i for i, s in enumerate(data["sample_id"]) if int(s) in test_ids])
    print(f"planner {planner.model_name}_seed{planner.seed} ({planner.cfg.output_mode}) on "
          f"{len(idx)} test tasks ...", flush=True)
    started = time.perf_counter()
    proposals = planner.propose(data["q"][idx, 0], data["path"][idx])
    proposal_seconds = (time.perf_counter() - started) / len(idx)
    jobs = [(int(data["sample_id"][i]), data["path"][i], data["q"][i, 0], proposals[k], planner.gen_cfg)
            for k, i in enumerate(idx)]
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
    args.output = args.output or args.model / "planner_eval"
    args.output.mkdir(parents=True, exist_ok=True)
    tm._write_csv(args.output / "planner_eval.csv", rows)
    (args.output / "planner_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report["infeasible_reported"] == 0


def plan_command(args: argparse.Namespace) -> bool:
    planner = Planner(args.model, args.which, args.seed, args.data / "config.json" if args.data else None)
    with args.path.open(newline="", encoding="utf-8") as handle:
        path = np.array([[float(r["x_d"]), float(r["y_d"])] for r in csv.DictReader(handle)])
    result = planner.plan(np.array(args.start), path)
    info = {k: v for k, v in result.info.items() if k != "metrics"}
    if not result.feasible:
        print(json.dumps({"feasible": False, **info}, indent=2, default=float))
        print("No feasible trajectory found: the task is reported infeasible.")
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
    ok = plan_command(args) if args.command == "plan" else evaluate(args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
