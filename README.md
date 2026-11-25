# Actuator Optimization

## Automated trajectory data generation

`data_generator.py` creates solver-labelled training data for the planar 2R--1P
manipulator described in `document.txt`. For each sample it:

1. samples a start configuration and a reachable goal **position**;
2. generates a line, Bezier, or sinusoidal Cartesian path between them, timed
   with a minimum-jerk profile so the end-effector starts and ends at rest;
3. solves the constrained trajectory optimisation with the start
   configuration fixed and the **final configuration chosen by the optimiser**
   (`--fix-goal` fixes it instead);
4. keeps the sample only if an independent validator confirms tracking, joint
   bounds, velocity limits, and rest-to-rest acceleration limits (including
   start-up from rest and stopping to rest).

```bash
# Create an isolated environment; do not install packages into system Python.
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python data_generator.py generate --output data/generated_v2 --samples 500 --waypoints 31 --workers 8
.venv/bin/python data_generator.py inspect --output data/generated_v2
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

`generate` resumes an interrupted run in the same directory, and refuses to
add to a directory generated with different settings, so datasets are never
mixed. `inspect` re-validates every saved trajectory from the CSV files and
exits with a non-zero status if anything is wrong.

The implementation is kinematic: it enforces Cartesian tracking,
configuration, velocity, and acceleration limits. It does not yet model motor
torque, link dynamics, or obstacles.

The optimiser uses SciPy SLSQP, which is CPU-only. Use `--workers` to solve
independent candidate paths in parallel; set it to the number of CPU cores you
wish to use (for example, `--workers 8`).
