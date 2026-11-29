#!/usr/bin/env python3
"""Automated tools for "jerky" (v2-recipe) trajectory labels.

The v2 dataset was solved with the v3 constraints but *without* the jerk
penalty, so on poorly conditioned start postures its optimum escapes the
start posture at the acceleration limit.  Those labels are used as negative
examples (the "with" NN model).  To create more of them for new tasks, the
v2 recipe must be reproducible with the current solver code.

check
    Re-solves a sample of the original tasks with the v2 settings (loaded from
    the v2 config.json, i.e. jerk weight 0) and compares every result with the
    saved v2 label, automatically:
      * trajectory distance (scaled RMS and max joint difference),
      * v2 objective of re-solve vs. saved label (which one is lower),
      * jerky classification agreement (start/stop accel >= threshold).
    Writes recipe_check.csv (one row per task) and recipe_check.json, prints a
    PASS/FAIL verdict and exits 0 on PASS, 1 on FAIL.  No manual inspection.

generate
    Solves every v3 task that has no v2 label yet (sample_id above the last
    v2 sample) with the v2 recipe, and writes the labels in the generator's
    CSV format to a new folder.  Rows keep the v3 sample_id and attempt, so
    train_models.py pairs them with v3 exactly like the original v2 data.
    All tasks are solved (no prefilter), so no kind of jerky case is missed.
    Resumable: rerunning continues after the last saved sample.  Ends with
    an automatic verify.

verify
    Re-checks every saved label automatically: same task as v3 (attempt,
    start state, path), feasible under the v2 settings, and its saved metrics
    match a fresh validation.  Prints counts (incl. how many are jerky) and a
    PASS/FAIL verdict; exits 0/1.

Examples
--------
python3 jerk_pairs.py check --v2 data/generated_v2 --v3 data/generated_v3 \\
    --output results/jerk_recipe_check --samples 60 --workers 12
python3 jerk_pairs.py generate --v2 data/generated_v2 --v3 data/generated_v3 \\
    --output data/generated_v2_recipe_extra --workers 14
python3 jerk_pairs.py verify --v2 data/generated_v2 --v3 data/generated_v3 \\
    --output data/generated_v2_recipe_extra
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import data_generator as dg
from train_models import _write_csv, load_dataset

# Acceptance criteria for the recipe check (all must hold).
SAME_LABEL_RMS = 1e-3          # scaled RMS distance counted as "the same optimum"
MIN_SAME_FRACTION = 0.90       # share of tasks that must land on the same optimum
COST_TOLERANCE = 1e-6          # relative: a different optimum is acceptable if it is no worse
MIN_CLASS_AGREEMENT = 0.95     # jerky / not-jerky must agree on this share of tasks
JERK_THRESHOLD = 0.99


def _solve(task: tuple) -> dict[str, Any]:
    sample_id, path, q_start, v2_label, cfg = task
    started = time.perf_counter()
    q, diagnostics = dg.solve_trajectory(path, q_start, q_start, cfg)
    row: dict[str, Any] = {"sample_id": sample_id, "seconds": round(time.perf_counter() - started, 3),
                           "solver_message": diagnostics.get("message", diagnostics.get("reason", ""))}
    v2_valid, v2_metrics = dg.validate_trajectory(v2_label, path, cfg, q_start)
    v2_cost = dg.trajectory_cost(v2_label, cfg.robot, cfg.weights)
    row.update(v2_ratio=v2_metrics["max_boundary_acceleration_ratio"], v2_cost=v2_cost)
    if q is None:
        row.update(resolved=False)
        return row
    valid, metrics = dg.validate_trajectory(q, path, cfg, q_start)
    scale = np.asarray(cfg.robot.q_scale)
    cost = dg.trajectory_cost(q, cfg.robot, cfg.weights)
    row.update(resolved=True, valid=valid, new_ratio=metrics["max_boundary_acceleration_ratio"],
               new_cost=cost, cost_rel_diff=(cost - v2_cost) / abs(v2_cost) if v2_cost else 0.0,
               rms_scaled=float(np.sqrt(np.mean(((q - v2_label) * scale) ** 2))),
               max_joint_diff=float(np.max(np.abs(q - v2_label))))
    return row


def check(args: argparse.Namespace) -> bool:
    v2, v3 = load_dataset(args.v2), load_dataset(args.v3)
    cfg = v2["config"]  # v2 settings: jerk weight 0 (see data_generator._load_config)
    if cfg.weights.jerk != 0.0:
        raise RuntimeError("v2 config loaded with a non-zero jerk weight; recipe would not be v2")
    n = len(v2["sample_id"])
    # Same tasks in both folders?  Then path and start can come from either.
    if not (np.array_equal(v2["attempt"], v3["attempt"][:n]) and np.array_equal(v2["path"], v3["path"][:n])):
        raise RuntimeError("v2 and v3 do not hold the same tasks for the first samples")
    rng = np.random.default_rng(args.seed)
    jerky = np.where(v2["boundary_ratio"] >= JERK_THRESHOLD)[0]
    normal = np.where(v2["boundary_ratio"] < JERK_THRESHOLD)[0]
    half = args.samples // 2
    chosen = np.concatenate((rng.choice(jerky, min(half, len(jerky)), replace=False),
                             rng.choice(normal, args.samples - min(half, len(jerky)), replace=False)))
    tasks = [(int(v2["sample_id"][i]), v2["path"][i], v2["q"][i, 0], v2["q"][i], cfg) for i in chosen]
    print(f"re-solving {len(tasks)} original tasks with the v2 settings "
          f"({min(half, len(jerky))} jerky, {len(tasks) - min(half, len(jerky))} normal) ...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_solve, tasks))

    ok = [r for r in rows if r.get("resolved") and r.get("valid")]
    same = [r for r in ok if r["rms_scaled"] <= SAME_LABEL_RMS]
    no_worse = [r for r in ok if r["cost_rel_diff"] <= COST_TOLERANCE]
    agree = [r for r in ok if (r["new_ratio"] >= JERK_THRESHOLD) == (r["v2_ratio"] >= JERK_THRESHOLD)]
    jerky_rows = [r for r in ok if r["v2_ratio"] >= JERK_THRESHOLD]
    summary = {
        "tasks": len(rows), "solved_and_valid": len(ok),
        "same_optimum_fraction": len(same) / len(rows),
        "no_worse_cost_fraction": len(no_worse) / len(rows),
        "jerky_classification_agreement": len(agree) / len(rows),
        "jerky_tasks_reproduced_as_jerky": f"{sum(r['new_ratio'] >= JERK_THRESHOLD for r in jerky_rows)}"
                                           f"/{len(jerky_rows)}",
        "median_rms_scaled": float(np.median([r["rms_scaled"] for r in ok])) if ok else None,
        "max_rms_scaled": float(np.max([r["rms_scaled"] for r in ok])) if ok else None,
        "median_cost_rel_diff": float(np.median([r["cost_rel_diff"] for r in ok])) if ok else None,
        "criteria": {"same_label_rms": SAME_LABEL_RMS, "min_same_fraction": MIN_SAME_FRACTION,
                     "cost_tolerance": COST_TOLERANCE, "min_class_agreement": MIN_CLASS_AGREEMENT},
    }
    checks = {
        "all tasks solved and valid": len(ok) == len(rows),
        f">= {MIN_SAME_FRACTION:.0%} land on the same optimum": summary["same_optimum_fraction"] >= MIN_SAME_FRACTION,
        "no re-solve worse than the v2 label": len(no_worse) == len(ok),
        f">= {MIN_CLASS_AGREEMENT:.0%} jerky classification agreement":
            summary["jerky_classification_agreement"] >= MIN_CLASS_AGREEMENT,
    }
    summary["checks"] = checks
    summary["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "recipe_check.csv", rows)
    (args.output / "recipe_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary["verdict"] == "PASS"


def _solve_new(task: tuple) -> dict[str, Any]:
    """Solve one v3 task with the v2 recipe; return a generator-style record."""
    sample_id, attempt, family, path, q_start, cfg = task
    record: dict[str, Any] = {"sample_id": sample_id, "attempt": attempt, "path_family": family,
                              "q_start": q_start, "path_xy": path}
    q, solver = dg.solve_trajectory(path, q_start, q_start, cfg)
    record["solver"] = solver
    if q is None:
        record["kind"] = "solver_failure"
        return record
    valid, metrics = dg.validate_trajectory(q, path, cfg, q_start)
    record.update(q_trajectory=q, metrics=metrics, kind="accepted" if valid else "validation_failure")
    return record


def _v3_tasks(v3_folder: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    import csv
    with (v3_folder / "samples.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return load_dataset(v3_folder), rows


def _recipe(args: argparse.Namespace) -> tuple[dg.GenerationConfig, int]:
    """The v2 recipe settings and the last sample_id already covered by v2 data.

    With an existing v2 folder its settings are used and only later tasks are
    solved.  Without one (e.g. a fresh clone), the recipe is the v3 config with
    the jerk weight set to 0 -- exactly what v2 was (check: 300/300 identical) --
    and every v3 task is solved.
    """
    from dataclasses import replace
    if args.v2 is not None:
        v2 = load_dataset(args.v2)
        return v2["config"], int(v2["sample_id"].max())
    v3_cfg = dg._load_config(args.v3 / "config.json")
    return replace(v3_cfg, weights=replace(v3_cfg.weights, jerk=0.0), dataset_version=2), 0


def generate(args: argparse.Namespace) -> bool:
    import csv
    from dataclasses import asdict
    v3, v3_rows = _v3_tasks(args.v3)
    cfg, last_v2 = _recipe(args)
    if cfg.weights.jerk != 0.0:
        raise RuntimeError("v2 config loaded with a non-zero jerk weight; recipe would not be v2")
    files = dg.DatasetFiles(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(asdict(cfg), indent=2)
    if files.config.exists() and files.config.read_text(encoding="utf-8") != config_json:
        raise RuntimeError(f"{args.output} was generated with different settings; use a new folder")
    files.config.write_text(config_json, encoding="utf-8")
    (args.output / "recipe.json").write_text(json.dumps({
        "recipe": "v2 settings (no jerk penalty) solved on v3 tasks",
        "v2_source": str(args.v2), "v3_source": str(args.v3),
        "note": "sample_id and attempt are the v3 ones; pairs are matched by train_models.py"}, indent=2),
        encoding="utf-8")

    sample_of_attempt = {int(a): int(s) for a, s in zip(v3["attempt"], v3["sample_id"])}
    done: set[int] = set()
    if files.samples.exists():
        with files.samples.open(newline="", encoding="utf-8") as handle:
            done |= {int(r["sample_id"]) for r in csv.DictReader(handle)}
    if files.failures.exists():
        with files.failures.open(newline="", encoding="utf-8") as handle:
            done |= {sample_of_attempt[int(r["attempt"])] for r in csv.DictReader(handle)}
    # Interrupted writes: drop waypoint rows that have no summary row.
    if files.trajectories.exists() and files.samples.exists():
        saved, _ = dg._read_rows(files.samples, dg.SAMPLE_COLUMNS)
        ids = {r["sample_id"] for r in saved}
        rows, damaged = dg._read_rows(files.trajectories, dg.TRAJECTORY_COLUMNS)
        kept = [r for r in rows if r["sample_id"] in ids]
        if damaged or len(kept) != len(rows):
            dg._rewrite(files.trajectories, dg.TRAJECTORY_COLUMNS, kept)

    todo = [i for i, sid in enumerate(v3["sample_id"]) if sid > last_v2 and int(sid) not in done]
    print(f"{len(todo)} v3 tasks to solve with the v2 recipe ({len(done)} already done)", flush=True)
    tasks = [(int(v3["sample_id"][i]), int(v3["attempt"][i]), v3_rows[i]["path_family"],
              v3["path"][i], v3["q"][i, 0], cfg) for i in todo]
    jerky = 0
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, record in enumerate(pool.map(_solve_new, tasks, chunksize=8), start=1):
            if record["kind"] == "accepted":
                # Generator CSV format; keep the v3 sample_id so pairs line up.
                dg._persist_accepted(files, record, record["sample_id"], cfg)
                jerky += record["metrics"]["max_boundary_acceleration_ratio"] >= JERK_THRESHOLD
            else:
                dg._persist_failure(files, record, cfg)  # keyed by the v3 attempt number
            if count % 1000 == 0 or count == len(tasks):
                print(f"  {count}/{len(tasks)} solved, {jerky} jerky so far, "
                      f"{time.time() - started:.0f}s", flush=True)
    return verify(args)


def verify(args: argparse.Namespace) -> bool:
    """Automatic re-check of every saved recipe label against v3 and the v2 settings."""
    extra = load_dataset(args.output)
    v3 = load_dataset(args.v3)
    cfg, last_v2 = _recipe(args)
    index_v3 = {int(s): i for i, s in enumerate(v3["sample_id"])}
    with (args.output / "samples.csv").open(newline="", encoding="utf-8") as handle:
        import csv
        saved = {int(r["sample_id"]): r for r in csv.DictReader(handle)}
    problems: list[str] = []
    ratios = []
    for i, sid in enumerate(extra["sample_id"]):
        j = index_v3.get(int(sid))
        if j is None:
            problems.append(f"sample {sid}: not in v3")
            continue
        if (extra["attempt"][i] != v3["attempt"][j] or not np.array_equal(extra["q"][i, 0], v3["q"][j, 0])
                or not np.array_equal(extra["path"][i], v3["path"][j])):
            problems.append(f"sample {sid}: task differs from v3")
            continue
        valid, metrics = dg.validate_trajectory(extra["q"][i], extra["path"][i], cfg, v3["q"][j, 0])
        if not valid:
            problems.append(f"sample {sid}: fails validation")
        if abs(metrics["max_boundary_acceleration_ratio"] -
               float(saved[int(sid)]["max_boundary_acceleration_ratio"])) > 1e-9:
            problems.append(f"sample {sid}: saved metrics disagree with re-validation")
        ratios.append(metrics["max_boundary_acceleration_ratio"])
    ratios = np.array(ratios)
    failures = 0
    if (args.output / "failures.csv").exists():
        failures = sum(1 for _ in (args.output / "failures.csv").open(encoding="utf-8")) - 1
    expected = int((v3["sample_id"] > last_v2).sum())
    if len(extra["sample_id"]) + failures != expected:
        problems.append(f"{len(extra['sample_id'])} labels + {failures} failures != {expected} new v3 tasks")
    report = {
        "labels": int(len(ratios)), "failures": failures, "new_v3_tasks": expected,
        "jerky_labels": int((ratios >= JERK_THRESHOLD).sum()),
        "jerky_share": float((ratios >= JERK_THRESHOLD).mean()) if len(ratios) else 0.0,
        "problems": problems[:20], "problem_count": len(problems),
        "verdict": "PASS" if not problems else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return not problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="verify the v2 recipe reproduces the saved v2 labels")
    c.add_argument("--v2", type=Path, required=True)
    c.add_argument("--v3", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--samples", type=int, default=60)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=8)
    for name, helptext in (("generate", "solve all new v3 tasks with the v2 recipe, then verify"),
                           ("verify", "automatically re-check saved recipe labels")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--v2", type=Path, default=None,
                       help="existing v2 folder (optional): reuse its labels and solve only later tasks; "
                            "without it every v3 task is solved with the v2 recipe")
        p.add_argument("--v3", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    command = {"check": check, "generate": generate, "verify": verify}[args.command]
    sys.exit(0 if command(args) else 1)


if __name__ == "__main__":
    main()
