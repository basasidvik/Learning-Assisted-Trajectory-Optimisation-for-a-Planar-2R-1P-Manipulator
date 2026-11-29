#!/usr/bin/env python3
"""Train and compare two NN trajectory-proposal models for the 2R--1P arm.

Experiment
----------
``without``  trained on the v3 dataset only.
``with``     trained on the v3 dataset plus the jerky v2 cases: for every v2
             sample whose start/stop acceleration reached the limit, the
             matching v3 sample (same task: same start state and path) gets a
             margin penalty that pushes the prediction away from the jerky v2
             answer and towards the smooth v3 answer.

Everything else is identical: network, train/validation/test split, seeds,
and the shared loss terms (label, Cartesian tracking, joint/velocity/
acceleration limits, jerk).  Each model is trained with several seeds, in
parallel processes on the GPU when one is available.

The test split is then evaluated twice:
* raw NN proposals: label error, tracking error, limit violations, jerk and
  start-up acceleration (also for the "jerk-prone" test tasks, whose v2
  optimum jerked at the limit; these are never trained on);
* after optimiser refinement (the project's research question): the NN
  proposal replaces the IK warm start of the constrained optimiser, and
  success, iterations, solve time and final cost are compared with the IK
  warm-start baseline.

Outputs (CSV) in --output: split.csv, runs.csv, test_per_sample.csv,
summary.csv, plus models/*.pt.

Example
-------
python3 train_models.py --data data/generated_v3 \\
    --jerk-data data/generated_v2 data/generated_v2_recipe_extra \\
    --output results/jerk_comparison --seeds 5 --jobs 4 --workers 12
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

import data_generator as dg

Array = np.ndarray
MODELS = ("without", "with")


@dataclass
class TrainConfig:
    # "joint":  the network predicts theta1, theta2 and l2 at every waypoint.
    # "theta1": the network predicts only theta1; theta2 and l2 are completed
    #           exactly from the Cartesian path (the arm's single redundant
    #           degree of freedom), so proposals always lie on the path.
    # Default since the 20k comparison: exact-path proposals, smoothest, fewest
    # refinement iterations on jerk-prone tasks.
    output_mode: str = "theta1"
    hidden: int = 512
    layers: int = 3
    # The cosine schedule spans all epochs, so it must match the real run
    # length: with 1500 epochs, early stopping ended runs at ~600 while the
    # learning rate was still ~9e-4 (never annealed).
    epochs: int = 600
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    eval_every: int = 10
    patience: int = 200
    # Gradient-norm clip; prevents the one-batch loss spikes seen without it.
    grad_clip: float = 1.0
    # Loss weights (identical for both models, except pair which "without" never uses).
    # fk raised from 10: validation path error was the term that degraded first.
    fk_weight: float = 50.0
    jerk_weight: float = 10.0
    limit_weight: float = 1.0
    pair_weight: float = 1.0
    # Pair margin as a fraction of the distance between the v3 and v2 labels.
    pair_margin_fraction: float = 0.5
    jerk_threshold: float = 0.99
    split_seed: int = 0
    train_fraction: float = 0.70
    val_fraction: float = 0.15


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_dataset(folder: Path) -> dict[str, Any]:
    """Load a generator output folder into arrays ordered by sample_id."""
    with (folder / "samples.csv").open(newline="", encoding="utf-8") as handle:
        samples = list(csv.DictReader(handle))
    table = np.loadtxt(folder / "trajectories.csv", delimiter=",", skiprows=1, ndmin=2)
    n = len(samples)
    waypoints = int(samples[0]["waypoints"])
    if len(table) != n * waypoints:
        raise RuntimeError(f"{folder}: trajectories.csv does not match samples.csv")
    order = np.lexsort((table[:, 1], table[:, 0]))  # by sample_id, then k
    table = table[order]
    return {
        "sample_id": np.array([int(s["sample_id"]) for s in samples]),
        "attempt": np.array([int(s["attempt"]) for s in samples]),
        "boundary_ratio": np.array([float(s["max_boundary_acceleration_ratio"]) for s in samples]),
        "path": table[:, 3:5].reshape(n, waypoints, 2),
        "q": table[:, 5:8].reshape(n, waypoints, 3),
        "config": dg._load_config(folder / "config.json"),
    }


def combine_datasets(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate jerky-label folders; sample_ids must not overlap."""
    keys = ("sample_id", "attempt", "boundary_ratio", "path", "q")
    combined = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    if len(np.unique(combined["sample_id"])) != len(combined["sample_id"]):
        raise RuntimeError("jerk-data folders overlap in sample_id")
    combined["config"] = parts[0]["config"]
    return combined


def match_jerk_pairs(v3: dict[str, Any], v2: dict[str, Any], threshold: float) -> Array:
    """Return, for each v3 sample, the index of its jerky v2 counterpart or -1.

    A pair is only accepted when both datasets hold the identical task (same
    attempt, start configuration and Cartesian path).
    """
    pair = np.full(len(v3["sample_id"]), -1)
    index_v2 = {sid: i for i, sid in enumerate(v2["sample_id"])}
    for i, sid in enumerate(v3["sample_id"]):
        j = index_v2.get(sid)
        if j is None or v2["boundary_ratio"][j] < threshold:
            continue
        same_task = (v2["attempt"][j] == v3["attempt"][i] and
                     np.array_equal(v2["q"][j, 0], v3["q"][i, 0]) and
                     np.array_equal(v2["path"][j], v3["path"][i]))
        if not same_task:
            raise RuntimeError(f"sample {sid}: v2 and v3 tasks differ; pairs would be invalid")
        pair[i] = j
    return pair


def make_split(n: int, cfg: TrainConfig) -> Array:
    """0 = train, 1 = validation, 2 = test (fixed seed, by sample)."""
    order = np.random.default_rng(cfg.split_seed).permutation(n)
    split = np.full(n, 2)
    n_train = int(round(cfg.train_fraction * n))
    n_val = int(round(cfg.val_fraction * n))
    split[order[:n_train]] = 0
    split[order[n_train:n_train + n_val]] = 1
    return split


def split_rows(model_dir: Path, dataset: Path, split: str = "test") -> list[dict[str, str]]:
    """Rows of a model's split.csv for one dataset (sample_ids repeat across combined datasets)."""
    with (Path(model_dir) / "split.csv").open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == split]
    if rows and "source" in rows[0]:
        rows = [r for r in rows if r["source"] == Path(dataset).name]
    return rows


def features(q_start: Array, path: Array) -> Array:
    """NN input: start configuration + full Cartesian path."""
    return np.concatenate((q_start, path.reshape(len(path), -1)), axis=1)


def complete_from_theta1(theta1, path, l1: float, theta2_start, lib=np):
    """Exact inverse kinematics for the redundant 2R--1P arm given theta1.

    With the first joint fixed, the prismatic link must span the vector d from
    the elbow to the target, so l2 = |d| and theta1 + theta2 = atan2(d).  The
    result reproduces ``path`` exactly.  ``lib`` is numpy or torch; theta1 has
    shape (B, k), path (B, k, 2) and theta2_start (B,).  Returns (B, k, 3).

    theta2 is unwrapped continuously from theta2_start along the waypoints, so
    it never jumps by 2*pi between neighbours (a jump would look like an
    enormous acceleration to the loss and give useless gradients).
    """
    wrap = lambda a: lib.atan2(lib.sin(a), lib.cos(a))
    concat = (lambda parts: lib.cat(parts, -1)) if lib is not np else (lambda parts: np.concatenate(parts, -1))
    elbow_x, elbow_y = l1 * lib.cos(theta1), l1 * lib.sin(theta1)
    dx, dy = path[..., 0] - elbow_x, path[..., 1] - elbow_y
    l2 = lib.sqrt(dx * dx + dy * dy + 1e-18)
    relative = lib.atan2(dy, dx) - theta1
    steps = concat((wrap(relative[:, :1] - theta2_start[:, None]), wrap(relative[:, 1:] - relative[:, :-1])))
    theta2 = theta2_start[:, None] + lib.cumsum(steps, -1)
    return lib.stack((theta1, theta2, l2), -1)


def n_outputs(cfg: TrainConfig, n_waypoints: int) -> int:
    return (n_waypoints - 1) * (1 if cfg.output_mode == "theta1" else 3)


# --------------------------------------------------------------------------
# Training (torch imported lazily so CPU refinement workers stay light)
# --------------------------------------------------------------------------

def _torch_parts(robot: dg.RobotConfig, n_waypoints: int, device: str):
    import torch
    d1, d2, d3 = dg._difference_operators(n_waypoints)
    q_min, q_max, v_max, a_max, scale = robot.arrays()
    as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    return {k: as_t(v) for k, v in dict(d1=d1, d2=d2, d3=d3, q_min=q_min, q_max=q_max,
                                         v_max=v_max, a_max=a_max, scale=scale).items()}


def _build_model(n_in: int, n_out: int, cfg: TrainConfig):
    import torch.nn as nn
    layers, width = [], n_in
    for _ in range(cfg.layers):
        layers += [nn.Linear(width, cfg.hidden), nn.SiLU()]
        width = cfg.hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


def _losses(q_hat, q_true, path, parts, robot: dg.RobotConfig, cfg: TrainConfig,
            q_bad=None, has_bad=None) -> dict[str, Any]:
    """Loss terms for predicted trajectories q_hat (B, n, 3)."""
    import torch
    scale, dt = parts["scale"], robot.dt
    apply = lambda op, q: torch.einsum("kn,bnj->bkj", op, q)
    terms = {"label": (((q_hat - q_true) * scale) ** 2).mean()}
    phi = q_hat[..., 0] + q_hat[..., 1]
    fk = torch.stack((robot.l1 * torch.cos(q_hat[..., 0]) + q_hat[..., 2] * torch.cos(phi),
                      robot.l1 * torch.sin(q_hat[..., 0]) + q_hat[..., 2] * torch.sin(phi)), dim=-1)
    terms["fk"] = ((fk - path) ** 2).sum(-1).mean()
    terms["jerk"] = ((apply(parts["d3"], q_hat) * scale) ** 2).mean()
    span = parts["q_max"] - parts["q_min"]
    over = lambda x: torch.relu(x) ** 2
    terms["limits"] = (over(torch.abs(apply(parts["d1"], q_hat)) / dt / parts["v_max"] - 1).mean() +
                       over(torch.abs(apply(parts["d2"], q_hat)) / dt ** 2 / parts["a_max"] - 1).mean() +
                       over((parts["q_min"] - q_hat) / span).mean() + over((q_hat - parts["q_max"]) / span).mean())
    if q_bad is not None and has_bad is not None and bool(has_bad.any()):
        rms = lambda a, b: torch.sqrt((((a - b) * scale) ** 2).mean(dim=(1, 2)) + 1e-12)
        prediction, smooth, jerky = q_hat[has_bad], q_true[has_bad], q_bad[has_bad]
        # Zero once the prediction is closer to the smooth v3 answer than to the
        # jerky v2 answer by a margin (half their distance); never negative.
        margin = cfg.pair_margin_fraction * rms(smooth, jerky)
        terms["pair"] = (torch.relu(margin + rms(prediction, smooth) - rms(prediction, jerky)) ** 2).mean()
    return terms


def _shared_total(terms: dict[str, Any], cfg: TrainConfig):
    return (terms["label"] + cfg.fk_weight * terms["fk"] + cfg.jerk_weight * terms["jerk"] +
            cfg.limit_weight * terms["limits"])


def train_one(job: dict[str, Any]) -> dict[str, Any]:
    """Train one (model, seed) run; save the best-validation checkpoint."""
    import torch
    cfg, model_name, seed = TrainConfig(**job["cfg"]), job["model"], job["seed"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = np.load(job["arrays"])
    robot = dg._load_config(Path(job["config"])).robot
    parts = _torch_parts(robot, data["q"].shape[1], device)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)

    x_mean, x_std, y_mean, y_std = (t(data[k]) for k in ("x_mean", "x_std", "y_mean", "y_std"))
    scale = parts["scale"]

    def predict(net, x, q_start, path):
        y = net((x - x_mean) / x_std) * y_std + y_mean
        if cfg.output_mode == "theta1":
            theta1 = q_start[:, None, 0] + y * scale[0]
            rest = complete_from_theta1(theta1, path[:, 1:], robot.l1, q_start[:, 1], torch)
        else:
            rest = q_start[:, None, :] + y.view(len(x), -1, 3) * scale
        return torch.cat((q_start[:, None, :], rest), dim=1)

    split = data["split"]
    tensors = {}
    for name, mask in (("train", split == 0), ("val", split == 1)):
        tensors[name] = dict(x=t(data["x"][mask]), q=t(data["q"][mask]), path=t(data["path"][mask]),
                             q_bad=t(data["q_bad"][mask]), has_bad=torch.as_tensor(
                                 data["has_bad"][mask] & (model_name == "with"), device=device))
    train, val = tensors["train"], tensors["val"]

    net = _build_model(train["x"].shape[1], n_outputs(cfg, data["q"].shape[1]), cfg).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg.epochs)
    n_train = len(train["x"])
    best = {"score": float("inf"), "epoch": -1}
    history: list[dict[str, float]] = []
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        epoch_loss = torch.zeros((), device=device)
        epoch_terms = {k: torch.zeros((), device=device) for k in ("label", "fk", "jerk", "limits", "pair")}
        if (epoch - 1) % cfg.eval_every == 0:
            max_grad_norm = torch.zeros((), device=device)  # largest norm over the logging window
        steps = 0
        order = torch.randperm(n_train, device=device)
        for start in range(0, n_train, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            q_hat = predict(net, train["x"][idx], train["q"][idx, 0], train["path"][idx])
            terms = _losses(q_hat, train["q"][idx], train["path"][idx], parts, robot, cfg,
                            train["q_bad"][idx], train["has_bad"][idx])
            loss = _shared_total(terms, cfg) + cfg.pair_weight * terms.get("pair", 0.0)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            # Returns the norm before clipping, so spikes stay visible in the history.
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimiser.step()
            epoch_loss += loss.detach()
            for k in epoch_terms:
                if k in terms:
                    epoch_terms[k] += terms[k].detach()
            max_grad_norm = torch.maximum(max_grad_norm, grad_norm.detach())
            steps += 1
        scheduler.step()
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            net.eval()
            with torch.no_grad():
                terms = _losses(predict(net, val["x"], val["q"][:, 0], val["path"]), val["q"], val["path"],
                                parts, robot, cfg)
                # Model selection uses only the shared terms, so both models are chosen alike.
                score = float(_shared_total(terms, cfg))
            history.append({"epoch": epoch, "train_loss": float(epoch_loss) / steps,
                            **{f"train_{k}": float(v) / steps for k, v in epoch_terms.items()},
                            "max_grad_norm": float(max_grad_norm), "val_score": score,
                            **{f"val_{k}": float(v) for k, v in terms.items()},
                            "learning_rate": scheduler.get_last_lr()[0]})
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, **{f"val_{k}": float(v) for k, v in terms.items()}}
                torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, job["checkpoint"])
            elif epoch - best["epoch"] >= cfg.patience:
                break
    history_file = Path(job["checkpoint"]).parent.parent / "history" / f"{model_name}_seed{seed}.csv"
    history_file.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(history_file, history)
    return {"model": model_name, "seed": seed, "device": device, "epochs_run": epoch,
            "best_epoch": best["epoch"], "val_score": best["score"],
            **{k: v for k, v in best.items() if k.startswith("val_")},
            "train_seconds": round(time.time() - started, 1)}


def predict_numpy(checkpoint: Path, arrays: dict[str, Array], cfg: TrainConfig, mask: Array) -> Array:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    net = _build_model(arrays["x"].shape[1], n_outputs(cfg, arrays["q"].shape[1]), cfg).to(device)
    net.load_state_dict(torch.load(checkpoint, map_location=device))
    net.eval()
    with torch.no_grad():
        x = t(arrays["x"][mask])
        y = net((x - t(arrays["x_mean"])) / t(arrays["x_std"])) * t(arrays["y_std"]) + t(arrays["y_mean"])
    scale = arrays["scale"]
    q_start = arrays["q"][mask, 0]
    y = y.cpu().numpy().astype(float)
    if cfg.output_mode == "theta1":
        # Completed in float64, so the proposal lies on the path to ~1e-12 m.
        theta1 = q_start[:, None, 0] + y * scale[0]
        rest = complete_from_theta1(theta1, arrays["path"][mask, 1:], float(arrays["l1"]), q_start[:, 1])
    else:
        rest = q_start[:, None, :] + y.reshape(mask.sum(), -1, 3) * scale
    return np.concatenate((q_start[:, None, :], rest), axis=1)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def raw_metrics(q_hat: Array, q_true: Array, path: Array, cfg: dg.GenerationConfig) -> dict[str, float]:
    """Physical quality of one NN proposal (no optimiser involved)."""
    _, metrics = dg.validate_trajectory(q_hat, path, cfg, q_true[0])
    scale = np.asarray(cfg.robot.q_scale)
    tol = cfg.constraint_tolerance
    jerk = np.abs(dg.rest_jerks(q_hat, cfg.robot.dt))
    return {
        "raw_label_rms": float(np.sqrt(np.mean(((q_hat - q_true) * scale) ** 2))),
        "raw_tracking_error_mm": 1000 * metrics["max_tracking_error"],
        "raw_within_motion_limits": float(metrics["max_bound_violation"] <= tol and
                                          metrics["max_velocity_violation"] <= tol and
                                          metrics["max_acceleration_violation"] <= tol),
        "raw_start_stop_accel_ratio": metrics["max_boundary_acceleration_ratio"],
        "raw_peak_jerk": float(jerk.max()),
    }


def refine_with_fallback(path: Array, q_start: Array, initial: Array | None,
                         gen_cfg: dg.GenerationConfig, proposal_weight: float = 0.0
                         ) -> tuple[Array | None, dict[str, Any]]:
    """Refine an initial guess with the constrained optimiser; never trust it blindly.

    1. Refine from ``initial`` (the NN proposal) and validate independently.
       With ``proposal_weight`` (lambda_p) > 0 the objective also rewards
       staying near the proposal (document.txt, "Proposal refinement").
    2. If that fails, retry from the IK warm start with the plain objective
       (no proposal term, so it cannot be what blocks feasibility).
    3. If that fails too, return None: the task is reported infeasible, and
       the NN proposal is never presented as a valid trajectory.
    ``initial=None`` runs step 2 directly (the IK baseline).
    """
    info: dict[str, Any] = {"source": "none", "fallback_used": False, "iterations": 0,
                            "first_attempt_valid": False}
    started = time.perf_counter()
    attempts = [("nn", initial), ("ik", None)] if initial is not None else [("ik", None)]
    for name, guess in attempts:
        q, diagnostics = dg.solve_trajectory(path, q_start, q_start, gen_cfg, initial=guess,
                                             proposal=guess, proposal_weight=proposal_weight if guess is not None
                                             else 0.0)
        info["iterations"] += int(diagnostics.get("iterations", 0) or 0)
        valid = q is not None and dg.validate_trajectory(q, path, gen_cfg, q_start)[0]
        if name == attempts[0][0]:
            info["first_attempt_valid"] = bool(valid)
        if valid:
            info.update(source=name, fallback_used=(name == "ik" and initial is not None),
                        seconds=time.perf_counter() - started)
            return q, info
    info["seconds"] = time.perf_counter() - started
    return None, info


def refine_task(task: tuple) -> dict[str, float]:
    """Refine one test task from a given initial guess (None = IK baseline), with IK fallback."""
    path, q_start, initial, label_cost, gen_cfg = task[:5]
    proposal_weight = task[5] if len(task) > 5 else 0.0
    q, info = refine_with_fallback(path, q_start, initial, gen_cfg, proposal_weight)
    valid = q is not None
    cost = dg.trajectory_cost(q, gen_cfg.robot, gen_cfg.weights) if valid else float("nan")
    return {"refined_valid": float(valid), "refine_first_attempt_valid": float(info["first_attempt_valid"]),
            "refine_fallback": float(info["fallback_used"]), "refine_iterations": float(info["iterations"]),
            "refine_seconds": info["seconds"], "refined_cost_ratio": cost / label_cost if valid else float("nan")}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns: list[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _in_subset(row: dict[str, Any], subset: str) -> bool:
    if subset == "all":
        return True
    if subset == "jerk_prone":
        return bool(row["jerk_prone"])
    return subset.startswith("source:") and row.get("source") == subset[len("source:"):]


def summarise(per_sample: list[dict[str, Any]], subsets: list[str] | None = None) -> list[dict[str, Any]]:
    """Per model: mean +/- std across seeds of per-seed aggregates, per subset of test tasks."""
    subsets = subsets or ["all", "jerk_prone"]
    from scipy import stats
    metrics = {
        "raw_label_rms": np.mean, "raw_tracking_error_mm": np.mean,
        "raw_within_motion_limits": np.mean, "raw_start_stop_accel_ratio": np.median,
        "raw_start_stop_over_limit": None, "raw_peak_jerk": np.median,
        "refined_valid": np.mean, "refine_first_attempt_valid": np.mean, "refine_fallback": np.mean,
        "refine_iterations": np.median, "refine_seconds": np.median,
        "refined_cost_ratio": np.nanmedian,
    }
    groups: dict[tuple, dict[str, list[float]]] = {}
    for subset in subsets:
        rows = [r for r in per_sample if _in_subset(r, subset)]
        by_run: dict[tuple, list[dict[str, Any]]] = {}
        for r in rows:
            by_run.setdefault((r["model"], r["seed"]), []).append(r)
        for (model, seed), run_rows in by_run.items():
            target = groups.setdefault((subset, model), {m: [] for m in metrics})
            for name, reducer in metrics.items():
                if name.startswith("raw_") and model == "ik_baseline":
                    value = float("nan")  # the IK baseline has no NN proposal
                elif name == "raw_start_stop_over_limit":
                    value = float(np.mean([r["raw_start_stop_accel_ratio"] > 1 + 1e-6 for r in run_rows]))
                else:
                    value = float(reducer([r[name] for r in run_rows]))
                target[name].append(value)
    summary = []
    for (subset, model), values in sorted(groups.items()):
        row: dict[str, Any] = {"subset": subset, "model": model, "seeds": len(values["refined_valid"])}
        for name, series in values.items():
            row[f"{name}_mean"] = float(np.mean(series))
            row[f"{name}_std"] = float(np.std(series, ddof=1)) if len(series) > 1 else 0.0
        summary.append(row)
    # Welch t-test, "with" vs "without", per metric and subset.
    for subset in subsets:
        a, b = groups.get((subset, "with")), groups.get((subset, "without"))
        if not a or not b or len(a["refined_valid"]) < 2:
            continue
        row = {"subset": subset, "model": "p_value_with_vs_without", "seeds": len(a["refined_valid"])}
        for name in metrics:
            if np.std(a[name]) == 0 and np.std(b[name]) == 0:
                row[f"{name}_mean"] = 1.0
            else:
                row[f"{name}_mean"] = float(stats.ttest_ind(a[name], b[name], equal_var=False).pvalue)
        summary.append(row)
    return summary


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cfg = TrainConfig(epochs=args.epochs, fk_weight=args.fk_weight, output_mode=args.output_mode)
    out = args.output
    (out / "models").mkdir(parents=True, exist_ok=True)
    v3 = load_dataset(args.data)
    v2 = combine_datasets([load_dataset(folder) for folder in args.jerk_data])
    # The planner needs the robot limits and objective the labels were made with.
    (out / "generator_config.json").write_text((args.data / "config.json").read_text(encoding="utf-8"),
                                               encoding="utf-8")
    gen_cfg = v3["config"]
    pair = match_jerk_pairs(v3, v2, cfg.jerk_threshold)
    split = make_split(len(v3["sample_id"]), cfg)
    source = np.full(len(v3["sample_id"]), args.data.name)
    # Extra datasets (e.g. the hard tasks): each keeps its own fixed split, so their
    # test tasks are the same ones scored before retraining.  They have no jerk pairs.
    for folder in args.extra_data:
        extra = load_dataset(folder)
        same = (extra["config"].robot == gen_cfg.robot and extra["config"].weights == gen_cfg.weights
                and extra["q"].shape[1] == v3["q"].shape[1])
        if not same:
            raise RuntimeError(f"{folder} was generated with a different robot, objective or waypoint count")
        for key in ("sample_id", "attempt", "boundary_ratio", "path", "q"):
            v3[key] = np.concatenate((v3[key], extra[key]))
        pair = np.concatenate((pair, np.full(len(extra["sample_id"]), -1)))
        split = np.concatenate((split, make_split(len(extra["sample_id"]), cfg)))
        source = np.concatenate((source, np.full(len(extra["sample_id"]), folder.name)))
    n = len(v3["sample_id"])
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "split", "has_v2_jerk_pair", "source"])
        for sid, s, p, src in zip(v3["sample_id"], split, pair, source):
            writer.writerow([sid, ("train", "validation", "test")[s], int(p >= 0), src])

    q = v3["q"]
    scale = np.asarray(gen_cfg.robot.q_scale)
    x = features(q[:, 0], v3["path"])
    if cfg.output_mode == "theta1":
        y = (q[:, 1:, 0] - q[:, :1, 0]) / scale[0]
        # The exact completion must reproduce every label; otherwise the mode is invalid.
        completed = complete_from_theta1(q[:, 1:, 0], v3["path"][:, 1:], gen_cfg.robot.l1, q[:, 0, 1])
        worst = float(np.max(np.abs(completed - q[:, 1:])))
        if worst > 1e-6:
            raise RuntimeError(f"theta1 completion does not reproduce the labels (max error {worst:.2e})")
        print(f"theta1 mode: completion reproduces all labels (max error {worst:.1e})", flush=True)
    else:
        y = ((q[:, 1:] - q[:, :1]) / scale).reshape(n, -1)
    train_mask = split == 0
    q_bad = np.where(pair[:, None, None] >= 0, v2["q"][np.maximum(pair, 0)], q)
    kappa_start = dg.condition_numbers(q[:, 0], gen_cfg.robot)
    arrays = dict(x=x, q=q, path=v3["path"], split=split, q_bad=q_bad, has_bad=pair >= 0, scale=scale,
                  l1=np.float64(gen_cfg.robot.l1),
                  x_mean=x[train_mask].mean(0), x_std=x[train_mask].std(0) + 1e-8,
                  y_mean=y[train_mask].mean(0), y_std=y[train_mask].std(0) + 1e-8)
    arrays_file = out / "arrays.npz"
    np.savez(arrays_file, **arrays)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"split: train {int((split == 0).sum())}, validation {int((split == 1).sum())}, "
          f"test {int((split == 2).sum())}; v2 jerk pairs in train {int(((split == 0) & (pair >= 0)).sum())}",
          flush=True)

    # ---- training: every (model, seed) run in parallel processes -----------------
    jobs = [{"cfg": asdict(cfg), "model": m, "seed": s, "arrays": str(arrays_file),
             "config": str(args.data / "config.json"), "checkpoint": str(out / "models" / f"{m}_seed{s}.pt")}
            for s in range(args.seeds) for m in MODELS]
    todo = [j for j in jobs if args.retrain or not Path(j["checkpoint"]).exists()]
    runs_file = out / "runs.csv"
    run_rows = []
    if runs_file.exists() and not args.retrain:
        with runs_file.open(newline="", encoding="utf-8") as handle:
            run_rows = [r for r in csv.DictReader(handle)
                        if not any(j["model"] == r["model"] and str(j["seed"]) == r["seed"] for j in todo)]
    if todo:
        print(f"training {len(todo)} runs with {args.jobs} parallel jobs ...", flush=True)
        context = multiprocessing.get_context("spawn")  # CUDA requires spawn
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
            for result in pool.map(train_one, todo):
                print(f"  {result['model']:8s} seed {result['seed']}: best epoch {result['best_epoch']}, "
                      f"val score {result['val_score']:.3e}, {result['train_seconds']}s on {result['device']}",
                      flush=True)
                run_rows.append(result)
        _write_csv(runs_file, sorted(run_rows, key=lambda r: (r["model"], int(r["seed"]))))

    # ---- evaluation on the test split ---------------------------------------------
    test = np.where(split == 2)[0]
    label_cost = np.array([dg.trajectory_cost(q[i], gen_cfg.robot, gen_cfg.weights) for i in test])
    # "Jerk-prone" test tasks: those whose v2 optimum jerked at the limit.
    # They are never trained on (test split), for either model.
    hard = pair[test] >= 0
    print(f"evaluating {len(test)} test tasks ({int(hard.sum())} jerk-prone) ...", flush=True)
    per_sample: list[dict[str, Any]] = []
    tasks, owners = [], []
    for i, idx in enumerate(test):
        tasks.append((v3["path"][idx], q[idx, 0], None, label_cost[i], gen_cfg))
        owners.append(("ik_baseline", 0, i, None))
    for job in jobs:
        q_hat = predict_numpy(Path(job["checkpoint"]), arrays, cfg, split == 2)
        for i, idx in enumerate(test):
            tasks.append((v3["path"][idx], q[idx, 0], q_hat[i], label_cost[i], gen_cfg))
            owners.append((job["model"], job["seed"], i, raw_metrics(q_hat[i], q[idx], v3["path"][idx], gen_cfg)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        refined = list(pool.map(refine_task, tasks, chunksize=16))
    for (model, seed, i, raw), result in zip(owners, refined):
        row = {"model": model, "seed": seed, "source": str(source[test[i]]),
               "sample_id": int(v3["sample_id"][test[i]]), "jerk_prone": bool(hard[i]),
               "start_condition_number": float(kappa_start[test[i]])}
        row.update(raw or {k: float("nan") for k in ("raw_label_rms", "raw_tracking_error_mm",
                                                      "raw_within_motion_limits", "raw_start_stop_accel_ratio",
                                                      "raw_peak_jerk")})
        row.update(result)
        per_sample.append(row)
    _write_csv(out / "test_per_sample.csv", per_sample)
    subsets = ["all", "jerk_prone"]
    if args.extra_data:
        subsets += [f"source:{folder.name}" for folder in [args.data, *args.extra_data]]
    summary = summarise(per_sample, subsets)
    _write_csv(out / "summary.csv", summary)
    print_report(summary, subsets)


def print_report(summary: list[dict[str, Any]], subsets: list[str] | None = None) -> None:
    labels = [
        ("raw_label_rms", "NN: label error (RMS, scaled)", "{:.4f}"),
        ("raw_tracking_error_mm", "NN: max path error per task (mm)", "{:.2f}"),
        ("raw_within_motion_limits", "NN: proposals within limits", "{:.1%}"),
        ("raw_start_stop_accel_ratio", "NN: start/stop accel / limit (median)", "{:.3f}"),
        ("raw_start_stop_over_limit", "NN: start/stop accel over limit", "{:.1%}"),
        ("raw_peak_jerk", "NN: peak jerk rad/s^3 (median)", "{:.2f}"),
        ("refine_first_attempt_valid", "Refined: valid from NN start alone", "{:.1%}"),
        ("refine_fallback", "Refined: IK fallback used", "{:.2%}"),
        ("refined_valid", "Refined: valid (after fallback)", "{:.1%}"),
        ("refine_iterations", "Refined: iterations (median)", "{:.1f}"),
        ("refine_seconds", "Refined: solve seconds (median)", "{:.3f}"),
        ("refined_cost_ratio", "Refined: cost / optimiser label (median)", "{:.4f}"),
    ]
    for subset in subsets or ["all", "jerk_prone"]:
        rows = {r["model"]: r for r in summary if r["subset"] == subset}
        if not rows:
            continue
        print(f"\n=== test tasks: {subset} ===")
        print(f"{'metric':42s} {'without':>18s} {'with':>18s} {'IK baseline':>12s} {'p':>6s}")
        for key, label, fmt in labels:
            cells = []
            for model in ("without", "with"):
                r = rows.get(model)
                cells.append(f"{fmt.format(r[key + '_mean'])} ±{fmt.format(r[key + '_std'])}" if r else "-")
            base = rows.get("ik_baseline")
            base_cell = fmt.format(base[key + "_mean"]) if base and not np.isnan(base[key + "_mean"]) else "-"
            p = rows.get("p_value_with_vs_without")
            p_cell = f"{p[key + '_mean']:.3f}" if p else "-"
            print(f"{label:42s} {cells[0]:>18s} {cells[1]:>18s} {base_cell:>12s} {p_cell:>6s}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="v3 dataset folder")
    parser.add_argument("--jerk-data", type=Path, nargs="+", required=True,
                        help="one or more folders with jerky (v2-recipe) labels, keyed by v3 sample_id")
    parser.add_argument("--extra-data", type=Path, nargs="*", default=[],
                        help="additional labelled datasets (e.g. data/generated_hard), each with its own fixed split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--fk-weight", type=float, default=TrainConfig.fk_weight,
                        help="weight of the Cartesian path-error loss term")
    parser.add_argument("--output-mode", choices=("joint", "theta1"), default=TrainConfig.output_mode,
                        help="joint: predict all joints; theta1: predict theta1 and complete the rest "
                             "exactly from the path")
    parser.add_argument("--jobs", type=int, default=4, help="parallel training processes (share the GPU)")
    parser.add_argument("--workers", type=int, default=8, help="CPU processes for optimiser refinement")
    parser.add_argument("--retrain", action="store_true", help="retrain even if checkpoints exist")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
