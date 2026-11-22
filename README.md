# Actuator Optimization

## Automated trajectory data generation

`data_generator.py` creates solver-labelled training data for the planar 2R--1P
manipulator described in `document.txt`. It samples valid initial/final joint
configurations, derives reachable endpoint positions, generates line, Bezier,
and sinusoidal Cartesian paths, and keeps an example only after constrained
trajectory optimisation and independent validation succeed.

```bash
# Create an isolated environment; do not install packages into system Python.
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python data_generator.py generate --output data/generated --samples 500 --waypoints 31
.venv/bin/python data_generator.py inspect --output data/generated
```

On Windows PowerShell, activate the virtual environment with
`.venv\\Scripts\\Activate.ps1` instead. If `python3 -m venv .venv` reports that
`venv` is unavailable, install the distribution's `python3-venv` package first.

Each accepted `.npz` file contains `path_xy`, `q_trajectory`, `q_start`,
`q_goal`, and JSON metadata. Failed attempts are recorded in
`data/generated/failures.jsonl`, so they can later be used to train a separate
feasibility classifier or analyse difficult paths.

The initial implementation is kinematic: it enforces Cartesian tracking,
configuration, velocity, and acceleration limits. It does not yet model motor
torque, link dynamics, or obstacles.

