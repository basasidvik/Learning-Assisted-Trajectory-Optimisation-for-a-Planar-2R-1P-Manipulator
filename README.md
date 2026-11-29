# Actuator Optimization

Results and conclusions: [docs/REPORT.md](docs/REPORT.md). The trained planner
model is packaged in [trained_model/](trained_model/MODEL.md).

## Automated trajectory data generation

`data_generator.py` creates solver-labelled training data for the planar 2R--1P
manipulator described in `document.txt`. For each sample it:

1. samples a start configuration and a reachable goal **position**;
2. generates a line, Bezier, or sinusoidal Cartesian path between them, timed
   with a minimum-jerk profile so the end-effector starts and ends at rest;
3. solves the constrained trajectory optimisation with the start
   configuration fixed and the **final configuration chosen by the optimiser**
   (`--fix-goal` fixes it instead);
   The objective weighs movement effort, acceleration, jerk (including the
   jerk of starting from and stopping to rest), Jacobian conditioning and
   joint-limit margin; weights are in `ObjectiveWeights` and saved to
   `config.json`. The jerk term (weight 100, added in dataset version 3)
   stops the arm from snapping out of a poorly conditioned start posture at
   the acceleration limit;
4. keeps the sample only if an independent validator confirms tracking, joint
   bounds, velocity limits, and rest-to-rest acceleration limits (including
   start-up from rest and stopping to rest).

```bash
# Create an isolated environment; do not install packages into system Python.
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python data_generator.py generate --output data/generated_v3 --samples 500 --waypoints 31 --workers 8
.venv/bin/python data_generator.py inspect --output data/generated_v3
```

On Windows PowerShell, activate the virtual environment with
`.venv\\Scripts\\Activate.ps1` instead. If `python3 -m venv .venv` reports that
`venv` is unavailable, install the distribution's `python3-venv` package first.
The existing `.venv` in this folder was created under WSL, so run it from WSL.

### Output files (CSV, open directly in Excel or pandas)

| File | Contents |
| --- | --- |
| `samples.csv` | One row per accepted trajectory: start state, goal position, optimised final state, path length, solver objective, validation metrics. |
| `trajectories.csv` | One row per waypoint: `sample_id, k, t, x_d, y_d, theta1, theta2, l2`. Join to `samples.csv` on `sample_id`. |
| `failures.csv` | One row per rejected attempt with its start state, goal, and reason. |
| `failure_paths.csv` | The Cartesian path of each rejected attempt (for a later feasibility classifier). |
| `config.json` | Exact generation settings. |

### Hard tasks for detour planning (`--difficulty hard`)

```bash
.venv/bin/python data_generator.py generate --output data/generated_hard --difficulty hard --samples 10000 --workers 14
.venv/bin/python data_generator.py inspect --output data/generated_hard
```

Starts near the joint limits, large joint moves, strong curves and arcs around
the base. Each attempt is labelled in `detour_labels.csv`: `direct_ok`
(conventional waypoint-by-waypoint IK is already valid), `needs_detour` (IK
fails, the optimiser finds a valid trajectory), `unreachable_path` (a waypoint
lies outside the reachable workspace: proven infeasible) or
`no_solution_found` (reachable, but no valid trajectory from four starting
guesses). `inspect` recomputes every IK verdict and reachability certificate.
The 10k run gave 4,603 `needs_detour`, 5,397 `direct_ok`, 674
`unreachable_path` and 23 `no_solution_found`.

Each run makes at most `--max-attempts` attempts; by default this is twice the
number of samples still missing (at least 100), which is ample at the current
~99.8% acceptance rate. If a run stops short, re-run the same command to
resume.

`generate` resumes an interrupted run in the same directory, and refuses to
add to a directory generated with different settings, so datasets are never
mixed. `inspect` re-validates every saved trajectory from the CSV files and
exits with a non-zero status if anything is wrong.

The implementation is kinematic: it enforces Cartesian tracking,
configuration, velocity, and acceleration limits. It does not yet model motor
torque, link dynamics, or obstacles.

The optimiser uses SciPy SLSQP (CPU-only) with exact gradients of the
objective and constraints, typically ~0.2–0.5 s per trajectory. Use `--workers` to
solve independent candidate paths in parallel; set it to the number of CPU
cores you wish to use (for example, `--workers 8`). The script limits each
process to one BLAS thread, which is fastest for these small problems.

## Jerky negative examples (`jerk_pairs.py`)

The v2 dataset holds the same tasks solved *without* the jerk penalty; on
poorly conditioned start postures that optimum leaves the start at the
acceleration limit. These labels are used as negative examples in training.

```bash
# Automated check that the current code reproduces the saved v2 labels (PASS/FAIL, exit code)
.venv/bin/python jerk_pairs.py check --v2 data/generated_v2 --v3 data/generated_v3 --output results/jerk_recipe_check --samples 300 --workers 12
# Solve every v3 task beyond the v2 range with the v2 recipe, then verify automatically
.venv/bin/python jerk_pairs.py generate --v2 data/generated_v2 --v3 data/generated_v3 --output data/generated_v2_recipe_extra --workers 14
.venv/bin/python jerk_pairs.py verify --v2 data/generated_v2 --v3 data/generated_v3 --output data/generated_v2_recipe_extra
```

## NN training and comparison (`train_models.py`)

Trains two proposal networks per seed on a fixed 70/15/15 train/validation/test
split: `without` (v3 labels only) and `with` (v3 plus a margin penalty that
pushes predictions away from the jerky label of the same task). Runs in
parallel on the GPU; the test split is then evaluated on raw proposals and
after optimiser refinement (with IK fallback). Results are CSV files plus
graphs (`plot_convergence.py`).

```bash
# The current model: v3 + hard tasks, with the v2-recipe jerk pairs
.venv/bin/python train_models.py --data data/generated_v3 \
    --jerk-data data/generated_v2 data/generated_v2_recipe_extra \
    --extra-data data/generated_hard \
    --output results/hard_theta1 --seeds 5 --jobs 4 --workers 14
.venv/bin/python plot_convergence.py --results results/hard_theta1
# Package the best checkpoints (5.5 MB) into the versioned trained_model/ folder
.venv/bin/python planner.py export --model results/hard_theta1 --to trained_model
```

`--output-mode theta1` (default) predicts only θ₁ per waypoint and completes θ₂
and l₂ exactly from the path, so proposals always lie on the path;
`--output-mode joint` predicts all three joints (path-error weight
`--fk-weight`).

## Planner (`planner.py`)

The main pipeline from `document.txt`: NN proposal → constrained optimisation →
independent verification. If refinement from the NN proposal fails, it retries
from the IK warm start; if that fails too, the task is reported infeasible and
the NN proposal is never returned as valid. By default it uses the `with`
model's best-validation seed. The packaged model in `trained_model/` is in the
repository, so planning works without the datasets or `results/`.

```bash
# One task: start configuration + CSV with columns x_d, y_d (31 rows, first = start position)
.venv/bin/python planner.py plan --model trained_model --start 0.3 -0.8 0.35 --path my_path.csv --output my_trajectory.csv
# Whole test split: validity, fallback use, infeasible tasks, timing vs. IK-only
.venv/bin/python planner.py evaluate --model trained_model --data data/generated_v3 --workers 14
# Compare proposal weights (lambda_p) for both models on the test split
.venv/bin/python planner.py sweep --model trained_model --data data/generated_v3 --workers 14
```

### Feasibility pre-check

Before any solving, the planner checks exactly whether every waypoint lies in
the reachable workspace within the joint limits (θ₁ sweep with exact IK,
~2 ms). A path that leaves the workspace is reported infeasible immediately,
with the unreachable waypoints named, instead of after ~3–6 s of failed
solving. On all 30,000 solved v3 and hard samples it rejected none; it caught
all 674 `unreachable_path` hard attempts and all 49 failed v3 attempts. Tasks
that pass can still be infeasible for velocity/acceleration reasons, which the
optimiser decides. `--no-precheck` disables it.

```bash
.venv/bin/python planner.py precheck-eval --data data/generated_v3 data/generated_hard
```

### Permitted Cartesian deviation (`--path-tolerance`, ε_p in mm)

`planner.py plan --path-tolerance 5` lets every waypoint deviate up to 5 mm
from the path (document.txt: "an explicitly permitted Cartesian deviation").
The planner (1) rejects the task at once if a waypoint is farther than ε_p from
the reachable workspace (exact distance, ~2 ms), (2) plans a fully reachable
path exactly first, and (3) otherwise solves with ‖p(q_k) − p_d,k‖ ≤ ε_p,
starting from the projection of each waypoint onto the workspace. The result
says whether it is exact or approximate and its largest deviation.

```bash
.venv/bin/python planner.py tolerance-eval --data data/generated_hard --workers 14
```

On the 697 failed hard attempts the unreachable paths leave the workspace by a
median 72 mm (90%: 220 mm), so small tolerances recover few of them: at
5 / 20 / 50 mm, 9 / 30 / 75 of 674 get an approximate trajectory, 647 / 579 /
438 are proven infeasible, and the rest are not found. No returned trajectory
exceeded its tolerance.

### Redundancy and conditioning study (`workspace_study.py`)

```bash
.venv/bin/python workspace_study.py --hard data/generated_hard --output results/workspace_study --workers 14
```

Sweeps the redundant degree of freedom exactly at 68,000 workspace points
(`workspace_maps.png`, `failure_context.png`, `workspace_study.json`):
no point within ~0.33 m of the base is reachable (θ₂ cannot fold back), and the
angle limits remove 9% of the reachable area, mostly that dead zone and the
region behind the base; 24% of the reachable area has two or more separate
solution branches; poor conditioning (κ > 6) is never unavoidable (the best
achievable κ stays below ~3) but a ring at |p| ≈ l₁ forces it on configurations
with a short l₂. Conventional IK fails on detour tasks mostly in that ring and
the two-branch region (68% of failure points, against 24% of the area), with
l₂ at its limit in 74% of cases: the failures come from IK drifting into the
prismatic limit on the wrong branch, not from a lack of redundancy (median
valid θ₁ range at failure points 1.97 rad, against 1.33 rad overall).

`--proposal-weight` (λ_p, default 0) adds λ_p·Σ‖S_q(q_k − q̂_k)‖² to the refinement
objective, so the result stays near the NN proposal q̂; hard constraints are
unchanged and the IK fallback always uses λ_p = 0. λ_p = 0 uses the proposal
only as the starting guess and gives the optimum. On the 20k test split, larger
λ_p trades trajectory cost for speed (λ_p = 1: ~25% faster, median cost +5%)
with feasibility unaffected; it is a design choice, not something the
optimiser can pick itself.

## Baseline comparison (`ik_baselines.py`)

Compares, on the same test tasks and with the same validator, two
conventional waypoint-by-waypoint IK methods (weighted pseudo-inverse
resolved-rate IK, with and without a null-space term for joint-limit margin
and conditioning), the constrained optimiser from the IK warm start, and the
hybrid planner (document objective 8).

```bash
.venv/bin/python ik_baselines.py compare --model trained_model --data data/generated_v3 --workers 14
.venv/bin/python ik_baselines.py compare --model trained_model --data data/generated_v3 --tasks data/generated_hard --infeasible --workers 14
```

On the 3,000 test tasks: conventional IK is ~20–30× faster (~10 ms) but only
86–94% of its trajectories are valid, mostly because a joint reaches its limit
and the arm is clipped off the path; it also costs 25–75% more at the median
(worst 5%: 12–32×). Both trajectory-level methods are 100% valid at the
optimum cost; the hybrid takes 0.20 s against 0.31 s for the optimiser alone.
