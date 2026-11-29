#!/usr/bin/env python3
"""Redundancy and conditioning study of the planar 2R--1P arm (document.txt, objective 2).

For every point of a grid over the workspace, the arm's single redundant
degree of freedom is swept exactly: with theta1 fixed, the configuration
reaching the point is unique (l2 = |p - elbow|, theta2 = angle - theta1), so
the set of valid configurations is the set of theta1 values for which theta2
and l2 lie within their limits.  Per point this gives:

  reachable           some configuration reaches it within the limits
  redundancy width    total theta1 range (rad) of valid configurations
  branches            number of separate theta1 intervals: separate solution
                      families that cannot be joined without leaving the limits
  best / worst kappa  condition number of the scaled Jacobian (S_q as in the
                      optimiser) over the valid configurations
  share poor          share of valid configurations with kappa above a threshold
  removed by limits   share of the redundancy the joint-angle limits remove
                      (compared with the same arm without theta1/theta2 limits)

Overlays from the hard dataset show where conventional waypoint-by-waypoint
IK first fails on needs_detour tasks and where unreachable paths leave the
workspace.

Outputs in --output: workspace_grid.csv, ik_failure_points.csv,
workspace_study.json (summary numbers), workspace_maps.png,
failure_context.png.

Example
-------
python3 workspace_study.py --hard data/generated_hard --output results/workspace_study --workers 14
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import data_generator as dg

Array = np.ndarray
POOR_KAPPA = 6.0  # condition number regarded as poor (every v2 task above it jerked)


def scaled_condition(theta1: Array, theta2: Array, l2: Array, robot: dg.RobotConfig) -> Array:
    """Condition number of J * S_q, vectorised, via the 2x2 matrix (J S)(J S)^T."""
    s = np.asarray(robot.q_scale)
    phi = theta1 + theta2
    row_x = np.stack((-(robot.l1 * np.sin(theta1) + l2 * np.sin(phi)) * s[0], -l2 * np.sin(phi) * s[1],
                      np.cos(phi) * s[2]))
    row_y = np.stack(((robot.l1 * np.cos(theta1) + l2 * np.cos(phi)) * s[0], l2 * np.cos(phi) * s[1],
                      np.sin(phi) * s[2]))
    a, b, c = (row_x ** 2).sum(0), (row_x * row_y).sum(0), (row_y ** 2).sum(0)
    half_gap = np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    largest, smallest = (a + c) / 2 + half_gap, np.maximum((a + c) / 2 - half_gap, 1e-15)
    return np.sqrt(largest / smallest)


def _runs(valid: Array) -> Array:
    """Number of separate True intervals per row."""
    starts = valid[:, 1:] & ~valid[:, :-1]
    return starts.sum(1) + valid[:, 0]


def analyse_points(job: tuple) -> dict[str, Array]:
    points, robot, samples = job
    q_min, q_max, _, _, _ = robot.arrays()
    theta1 = np.linspace(q_min[0], q_max[0], samples)[None, :]
    step = theta1[0, 1] - theta1[0, 0]
    dx = points[:, 0:1] - robot.l1 * np.cos(theta1)
    dy = points[:, 1:2] - robot.l1 * np.sin(theta1)
    l2 = np.hypot(dx, dy)
    theta2 = (np.arctan2(dy, dx) - theta1 + np.pi) % (2 * np.pi) - np.pi
    l2_ok = (l2 >= q_min[2]) & (l2 <= q_max[2])
    valid = l2_ok & (theta2 >= q_min[1]) & (theta2 <= q_max[1])
    kappa = scaled_condition(np.broadcast_to(theta1, l2.shape), theta2, l2, robot)
    kappa_valid = np.where(valid, kappa, np.nan)
    # Same arm without angle limits: theta1 over a full turn, theta2 free.
    full = np.linspace(-np.pi, np.pi, samples)[None, :]
    free_l2 = np.hypot(points[:, 0:1] - robot.l1 * np.cos(full), points[:, 1:2] - robot.l1 * np.sin(full))
    free_width = ((free_l2 >= q_min[2]) & (free_l2 <= q_max[2])).sum(1) * (full[0, 1] - full[0, 0])
    width = valid.sum(1) * step
    with np.errstate(invalid="ignore", divide="ignore"):
        result = {
            "reachable": valid.any(1),
            "redundancy_width": width,
            "branches": _runs(valid),
            "best_kappa": np.nanmin(np.where(valid.any(1)[:, None], kappa_valid, np.inf), axis=1),
            "worst_kappa": np.nanmax(np.where(valid.any(1)[:, None], kappa_valid, -np.inf), axis=1),
            "share_poor": np.where(valid.any(1), (valid & (kappa > POOR_KAPPA)).sum(1) / np.maximum(valid.sum(1), 1),
                                   np.nan),
            "free_width": free_width,
            "removed_by_limits": np.where(free_width > 0, 1 - width / np.maximum(free_width, 1e-12), np.nan),
        }
    result["best_kappa"][~result["reachable"]] = np.nan
    result["worst_kappa"][~result["reachable"]] = np.nan
    return result


def _ik_failure(job: tuple) -> dict[str, Any] | None:
    """First waypoint where conventional IK leaves the path or breaks a motion limit."""
    sample_id, path, q_start, cfg = job
    q = dg.resolved_rate_ik(path, q_start, cfg.robot)
    error = np.linalg.norm(dg.forward_kinematics(q, cfg.robot.l1) - path, axis=1)
    q_min, q_max, v_max, a_max, _ = cfg.robot.arrays()
    velocity = np.abs(dg.velocities(q, cfg.robot.dt)) / v_max
    acceleration = np.abs(dg.rest_accelerations(q, cfg.robot.dt)) / a_max
    off_path = np.where(error > cfg.tracking_tolerance)[0]
    too_fast = np.where((velocity > 1 + 1e-6).any(1))[0] + 1
    too_sharp = np.where((acceleration > 1 + 1e-6).any(1))[0]
    events = [(int(off_path[0]), "path") if len(off_path) else None,
              (int(too_fast[0]), "velocity") if len(too_fast) else None,
              (int(too_sharp[0]), "acceleration") if len(too_sharp) else None]
    events = [e for e in events if e]
    if not events:
        return None
    k, kind = min(events)
    at_limit = [name for j, name in enumerate(("theta1", "theta2", "l2"))
                if min(q[k, j] - q_min[j], q_max[j] - q[k, j]) < 1e-6]
    return {"sample_id": sample_id, "waypoint": k, "kind": kind, "x": path[k, 0], "y": path[k, 1],
            "joint_at_limit": "+".join(at_limit)}


def run(args: argparse.Namespace) -> None:
    robot = dg.RobotConfig()
    reach = robot.l1 + robot.q_max[2]
    axis = np.linspace(-1.05 * reach, 1.05 * reach, args.grid)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    chunks = np.array_split(points, max(1, len(points) // 400))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(analyse_points, [(c, robot, args.theta_samples) for c in chunks]))
    grid = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "workspace_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", *grid])
        for i in range(len(points)):
            writer.writerow([f"{points[i, 0]:.5f}", f"{points[i, 1]:.5f}",
                             *(f"{float(grid[k][i]):.6g}" for k in grid)])

    # Overlay data from the hard dataset.
    failures, unreachable_points = [], []
    if args.hard:
        cfg = dg._load_config(args.hard / "config.json")
        import train_models as tm
        hard = tm.load_dataset(args.hard)
        with (args.hard / "detour_labels.csv").open(newline="", encoding="utf-8") as handle:
            labels = list(csv.DictReader(handle))
        detour_ids = {int(r["sample_id"]) for r in labels if r["category"] == "needs_detour"}
        index = {int(s): i for i, s in enumerate(hard["sample_id"])}
        jobs = [(sid, hard["path"][index[sid]], hard["q"][index[sid], 0], cfg) for sid in sorted(detour_ids)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            failures = [f for f in pool.map(_ik_failure, jobs, chunksize=16) if f]
        unreachable_attempts = {r["attempt"] for r in labels if r["category"] == "unreachable_path"}
        with (args.hard / "failure_paths.csv").open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if r["attempt"] in unreachable_attempts:
                    p = np.array([[float(r["x_d"]), float(r["y_d"])]])
                    if not dg.reachable_waypoints(p, robot)[0]:
                        unreachable_points.append(p[0])
        with (args.output / "ik_failure_points.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(failures[0]))
            writer.writeheader()
            writer.writerows(failures)

    summary = summarise(points, grid, failures, robot, args)
    (args.output / "workspace_study.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    plot(points, grid, failures, np.array(unreachable_points), robot, args)


def _value_at(points: Array, grid: dict[str, Array], xy: Array, key: str, spacing: float) -> Array:
    """Grid value at the nearest grid point (grid is regular)."""
    origin = points[0]
    n = int(round(np.sqrt(len(points))))
    col = np.clip(np.rint((xy[:, 0] - origin[0]) / spacing).astype(int), 0, n - 1)
    row = np.clip(np.rint((xy[:, 1] - origin[1]) / spacing).astype(int), 0, n - 1)
    return grid[key][row * n + col]


def summarise(points: Array, grid: dict[str, Array], failures: list[dict[str, Any]],
              robot: dg.RobotConfig, args: argparse.Namespace) -> dict[str, Any]:
    spacing = points[1, 0] - points[0, 0]
    cell = spacing ** 2
    reachable = grid["reachable"]
    free_reachable = grid["free_width"] > 0
    q_min, q_max, _, _, _ = robot.arrays()
    radius = np.hypot(points[:, 0], points[:, 1])
    out: dict[str, Any] = {
        "grid_points": int(len(points)), "grid_spacing_mm": 1000 * float(spacing),
        "theta1_samples": args.theta_samples, "poor_kappa_threshold": POOR_KAPPA,
        "reachable_area_m2": float(reachable.sum() * cell),
        "reachable_area_without_angle_limits_m2": float(free_reachable.sum() * cell),
        "area_lost_to_angle_limits": float(1 - reachable.sum() / free_reachable.sum()),
        "redundancy_width_rad": {p: float(np.percentile(grid["redundancy_width"][reachable], q))
                                 for p, q in (("p10", 10), ("median", 50), ("p90", 90))},
        "share_of_reachable_area_with_width_below_0.2_rad": float(np.mean(grid["redundancy_width"][reachable] < 0.2)),
        "share_of_reachable_area_with_two_or_more_branches": float(np.mean(grid["branches"][reachable] >= 2)),
        "max_branches": int(grid["branches"].max()),
        "share_of_reachable_area_where_poor_kappa_is_unavoidable": float(np.mean(grid["best_kappa"][reachable] > POOR_KAPPA)),
        "share_of_reachable_area_where_some_configuration_is_poor": float(np.mean(grid["worst_kappa"][reachable] > POOR_KAPPA)),
        "median_share_of_limits_removing_redundancy": float(np.nanmedian(grid["removed_by_limits"][reachable])),
        "best_kappa_by_distance_from_base": {
            f"{lo:.2f}-{hi:.2f} m": float(np.nanmedian(grid["best_kappa"][reachable & (radius >= lo) & (radius < hi)]))
            for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.25))
            if np.any(reachable & (radius >= lo) & (radius < hi))},
        "kappa_with_shortest_link_vs_longest": {
            "l2_min": float(np.median(scaled_condition(np.zeros(181), np.linspace(-2.5, 2.5, 181),
                                                       np.full(181, q_min[2]), robot))),
            "l2_max": float(np.median(scaled_condition(np.zeros(181), np.linspace(-2.5, 2.5, 181),
                                                       np.full(181, q_max[2]), robot))),
        },
    }
    if failures:
        xy = np.array([[f["x"], f["y"]] for f in failures])
        width = _value_at(points, grid, xy, "redundancy_width", spacing)
        branches = _value_at(points, grid, xy, "branches", spacing)
        best = _value_at(points, grid, xy, "best_kappa", spacing)
        kinds: dict[str, int] = {}
        limits: dict[str, int] = {}
        for f in failures:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
            limits[f["joint_at_limit"] or "none"] = limits.get(f["joint_at_limit"] or "none", 0) + 1
        out["conventional_ik_failures_on_needs_detour_tasks"] = {
            "tasks": len(failures), "first_failure_kind": kinds, "joint_at_limit_at_failure": limits,
            "median_redundancy_width_at_failure_rad": float(np.nanmedian(width)),
            "median_redundancy_width_whole_workspace_rad": out["redundancy_width_rad"]["median"],
            "share_at_points_with_two_or_more_branches": float(np.mean(branches >= 2)),
            "median_best_kappa_at_failure": float(np.nanmedian(best)),
        }
    return out


def plot(points: Array, grid: dict[str, Array], failures: list[dict[str, Any]], unreachable: Array,
         robot: dg.RobotConfig, args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = int(round(np.sqrt(len(points))))
    extent = (points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max())
    image = lambda key: grid[key].reshape(n, n).astype(float)
    masked = lambda key: np.ma.masked_where(~grid["reachable"].reshape(n, n), image(key))
    panels = [
        ("Solution branches (0 = unreachable)", image("branches"), "viridis", None),
        ("Redundancy width: valid θ₁ range (rad)", masked("redundancy_width"), "magma", None),
        ("Best achievable condition number κ", masked("best_kappa"), "cividis_r", (1, 12)),
        ("Worst valid condition number κ", masked("worst_kappa"), "cividis_r", (1, 30)),
        (f"Share of valid configurations with κ > {POOR_KAPPA:g}", masked("share_poor"), "Reds", (0, 1)),
        ("Share of redundancy removed by θ₁/θ₂ limits", masked("removed_by_limits"), "Blues", (0, 1)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    for ax, (title, data, cmap, limits) in zip(axes.ravel(), panels):
        shown = ax.imshow(data, origin="lower", extent=extent, cmap=cmap,
                          vmin=None if limits is None else limits[0], vmax=None if limits is None else limits[1])
        fig.colorbar(shown, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=11)
        ax.plot(0, 0, "k+", markersize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.suptitle("2R–1P arm: redundancy and conditioning over the workspace "
                 f"(l1 = {robot.l1} m, l2 ∈ [{robot.q_min[2]}, {robot.q_max[2]}] m, θ ∈ [{robot.q_min[0]}, {robot.q_max[0]}] rad)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(args.output / "workspace_maps.png", dpi=130)
    plt.close(fig)

    if failures or len(unreachable):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        for ax, (key, title, cmap) in zip(axes, (("redundancy_width", "Redundancy width (rad)", "magma"),
                                                 ("branches", "Solution branches", "viridis"))):
            data = masked(key) if key != "branches" else image(key)
            shown = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, alpha=0.85)
            fig.colorbar(shown, ax=ax, shrink=0.8)
            if failures:
                xy = np.array([[f["x"], f["y"]] for f in failures])
                ax.scatter(xy[:, 0], xy[:, 1], s=3, c="cyan", label="conventional IK first fails (needs_detour)")
            if len(unreachable):
                ax.scatter(unreachable[:, 0], unreachable[:, 1], s=2, c="red", label="unreachable waypoints")
            ax.set_title(title)
            ax.set_aspect("equal")
            ax.legend(loc="lower left", fontsize=8, markerscale=4)
        fig.suptitle("Where hard tasks fail: conventional IK failure points and unreachable waypoints")
        fig.tight_layout()
        fig.savefig(args.output / "failure_context.png", dpi=130)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hard", type=Path, default=None, help="hard dataset for the failure overlays")
    parser.add_argument("--output", type=Path, default=Path("results/workspace_study"))
    parser.add_argument("--grid", type=int, default=261, help="grid points per axis")
    parser.add_argument("--theta-samples", type=int, default=2001, help="theta1 values per grid point")
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
