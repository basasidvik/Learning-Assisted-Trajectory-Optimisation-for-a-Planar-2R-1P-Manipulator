# Learning-assisted trajectory planning for a planar 2R–1P manipulator: results

This report summarises what was built and measured for the project defined in
`document.txt`: neural-network (NN) proposals that a constrained optimiser
refines and verifies. It answers the central research question,

> Can learned proposals make constrained trajectory optimisation faster or more
> reliable without sacrificing the guarantees provided by explicit kinematic
> and mechanical constraints?

**Short answer: yes, for speed; reliability is matched, and the guarantees are
kept.** The hybrid planner (NN proposal → optimisation → verification, with IK
fallback) produced a valid trajectory at the optimum cost on 100% of 4,500 test
tasks, including 1,500 deliberately hard ones, about 35–45% faster than the
optimiser started from inverse kinematics (IK). Conventional waypoint-by-waypoint
IK was 20–30× faster still but invalid on 6–14% of ordinary tasks and on 75–100%
of tasks that need a detour. Infeasible tasks are never presented as solved.

All numbers come from the scripts in this repository; the commands are in
`README.md`. Robot parameters are placeholders (section 9).

---

## 1. Robot and problem

| | |
|---|---|
| Arm | planar, θ₁ and θ₂ revolute, l₂ prismatic; l₁ = 0.55 m |
| Joint limits | θ₁, θ₂ ∈ [−2.5, 2.5] rad; l₂ ∈ [0.08, 0.70] m |
| Motion limits | velocity (2.5, 2.5 rad/s, 0.65 m/s); acceleration (14, 14 rad/s², 4 m/s²) |
| Task | follow a Cartesian path of 31 waypoints, Δt = 0.1 s (3 s), start and stop at rest |
| Redundancy | 3 joints, 2 task coordinates: one redundant degree of freedom |

The optimiser (SciPy SLSQP with exact gradients) minimises a weighted sum of
movement effort, acceleration, jerk (weight 100, including start-up from and
stopping to rest), Jacobian conditioning above κ = 3, and joint-limit margin,
subject to exact path tracking, joint bounds, velocity and acceleration limits.
The start configuration is fixed; the optimiser chooses the final configuration.

## 2. Data

| Dataset | Tasks | Content |
|---|---|---|
| v3 (standard) | 20,000 accepted, 49 failed | moderate moves away from the joint limits; acceptance 99.8% |
| v2-recipe pairs | 2,301 | the same tasks solved *without* the jerk penalty, where that optimum leaves the start at the acceleration limit (“jerky”) |
| hard | 10,000 accepted, 697 failed | starts near limits, large moves, strong curves, arcs around the base; every attempt labelled |

Hard-task labels (from conventional IK and an exact reachability check):

| Category | Count | Meaning |
|---|---|---|
| `direct_ok` | 5,397 | conventional IK is already valid |
| `needs_detour` | 4,603 | IK fails, the optimiser finds a valid trajectory |
| `unreachable_path` | 674 | a waypoint lies outside the reachable workspace (proven infeasible) |
| `no_solution_found` | 23 | reachable, but no valid trajectory from four starting guesses |

Every dataset is re-validated by `inspect` (each trajectory, each label,
each reachability certificate) with zero problems. Splits are fixed 70/15/15 by
task, separately per dataset.

## 3. The proposal network

* **Output: θ₁ only.** The network predicts θ₁ at every waypoint; θ₂ and l₂ are
  completed exactly from the path (for fixed θ₁ the configuration reaching a
  point is unique). Proposals therefore always lie exactly on the path. This
  replaced an earlier joint-space network that had to trade label accuracy
  against 6–15 mm path error through a loss weight.
* **Training data:** v3 + hard training splits (21,000 tasks), 600 epochs with a
  cosine learning-rate schedule and gradient clipping, 5 seeds, on the GPU.
* **Loss:** label error, path error, jerk, and penalties for exceeding joint,
  velocity and acceleration limits; the “with” variant adds a margin penalty
  that pushes predictions away from the jerky v2 answer of the same task.

![Training convergence](figures/training_convergence.png)

## 4. Main comparison

Same test tasks, same validator for every method. Cost is relative to the
optimiser’s label; time is the median per task.

**Standard tasks (3,000):**

| Method | Valid | Cost (median / worst 5%) | Time |
|---|---|---|---|
| NN proposal alone | 99.4% | 1.49 / 3.8 | 0.1 ms |
| Conventional IK (pseudo-inverse) | 86.2% | 1.25 / 32.0 | 9 ms |
| Conventional IK + null space | 93.5% | 1.75 / 12.3 | 13 ms |
| Optimiser from IK start | 100% | 1.00 / 1.00 | 297 ms |
| **Hybrid: NN + optimiser** | **100%** | **1.00 / 1.00** | **203 ms** |

**Hard tasks (1,500), with the `needs_detour` subset (728):**

| Method | Valid (all) | Valid (needs detour) | Cost (median, all) | Time |
|---|---|---|---|---|
| NN proposal alone | 88.2% | 78.7% | 1.36 | 0.3 ms |
| Conventional IK | 51.5% | **0.0%** | 1.85 | 9 ms |
| Conventional IK + null space | 61.9% | 25.4% | 1.80 | 13 ms |
| Optimiser from IK start | 99.9% | 99.9% | 1.00 | 324 ms |
| **Hybrid** | **100%** | **100%** | **1.00** | **206 ms** |

* The hybrid needed the IK fallback on about 0.8% of hard tasks and 0.1% of
  standard tasks; with it, no test task failed.
* Absolute times depend on machine load (the IK-start baseline itself varied
  between 0.27 and 0.60 s across runs); the ratio hybrid/optimiser was stable at
  0.6–0.7.

![Optimiser convergence](figures/optimiser_convergence.png)

**Why conventional IK fails.** It solves one waypoint at a time. In 74% of
detour cases the sliding link l₂ is at its limit at the failure point; the arm
is clipped off the path by a median 49 mm. The optimiser sees the whole path
and uses the redundancy early (section 7).

## 5. Jerk and smoothness

The first dataset (v2) had no jerk penalty: in 11% of tasks the optimum left a
poorly conditioned start posture at the acceleration limit within one 0.1 s
step. Adding a jerk penalty (v3) removed this (start-up acceleration at the
limit: 564 → 0 tasks; median peak jerk 15.2 → 1.8 rad/s³) without worsening
conditioning.

The jerky v2 labels were then used as negative examples (“with” model):

| Training data | Start/stop acceleration on jerk-prone tasks (without → with) | p |
|---|---|---|
| 5k tasks | 0.127 → 0.088 of the limit | < 0.001 |
| 20k tasks + 2,301 pairs | 0.150 → 0.106 | 0.014 |
| 20k + hard tasks | 0.139 → **0.081**; peak jerk 11.6 → 7.4 rad/s³ | < 0.001 |

The effect is real for the raw NN proposals and costs nothing elsewhere, but
after refinement both variants reach the same optimum. It matters only where
proposals are used directly or kept close during refinement (section 6).

## 6. Proposal weight λ_p

The document’s refinement adds λ_p·Σ‖S_q(q_k − q̂_k)‖² to keep the result near
the proposal. Sweep on 3,000 standard test tasks (“with” model):

| λ_p | Feasible | Cost (median / worst 5%) | Iterations | Time |
|---|---|---|---|---|
| 0 | 100% | 1.000 / 1.00 | 46 | 0.19 s |
| 0.01 | 100% | 1.003 / 1.06 | 45 | 0.19 s |
| 0.1 | 100% | 1.021 / 1.31 | 39 | 0.18 s |
| 1 | 100% | 1.055 / 1.73 | 30 | 0.14 s |
| 10 | 100% | 1.098 / 1.99 | 32 | 0.15 s |

λ_p trades trajectory cost for speed and never affects feasibility. It cannot
be chosen by the optimiser itself (it would always pick 0). Default: 0.

## 7. Workspace, redundancy and conditioning

An exact sweep of the redundant degree of freedom at 68,000 workspace points:

![Workspace maps](figures/workspace_maps.png)

* **Dead zone at the base.** No point within ~0.33 m of the base is reachable:
  θ₂ (±2.5 rad) cannot fold the arm back. Together with the region behind the
  base, the angle limits remove 9% of the reachable area.
* **Separate solution branches** cover 24% of the reachable area (up to 3).
* **Poor conditioning is never forced.** The best achievable κ stays below ~3
  everywhere, but on a ring at |p| ≈ l₁ configurations with a short l₂ reach
  κ = 20–30 (median κ 5.8 with l₂ at its minimum against 1.8 at full extension).
* **Where hard tasks fail:** conventional-IK failure points concentrate in that
  ring and the two-branch region (68% of failures, 24% of the area), where the
  redundancy is in fact wide (median valid θ₁ range 1.97 rad against 1.33 rad
  overall). The failures come from staying on the wrong branch and running into
  the l₂ limit, not from a lack of redundancy. Unreachable waypoints lie in the
  base dead zone and beyond full extension.

![Failure context](figures/failure_context.png)

## 8. Infeasible tasks

**Exact pre-check.** Before any solving, the planner checks whether every
waypoint is reachable within the joint limits (~2 ms):

| Ground truth | Tasks | Rejected | Passed to the planner |
|---|---|---|---|
| Solved (feasible) | 30,000 | **0** | 30,000 |
| Unreachable path (hard) | 674 | **674** | 0 |
| Failed v3 attempts | 49 | **49** | 0 |
| No solution found | 23 | 0 | 23 |

Rejecting an unreachable task now takes milliseconds instead of 3–6.5 s of
failed solving. A learned classifier was not built: the only infeasibility the
geometry cannot decide (velocity/acceleration-limited) occurred 23 times, and 6
of those proved solvable by the hybrid.

**Permitted deviation ε_p.** With a tolerance, each waypoint may miss the path
by up to ε_p:

| ε_p | Proven infeasible | Approximate trajectory | Not found |
|---|---|---|---|
| 1 mm | 671 | 6 | 20 |
| 5 mm | 647 | 12 | 38 |
| 20 mm | 579 | 36 | 82 |
| 50 mm | 438 | 86 | 173 |

(674 unreachable + 23 unsolved tasks.) No returned trajectory exceeded its
tolerance. The unreachable paths leave the workspace by a median 72 mm, so small
tolerances rescue few of them; “not found” tasks are within tolerance but
unsolved from the workspace-projection start.

## 9. Limitations

* **Placeholder robot.** Link length, joint ranges and actuator limits are
  assumptions; real values require regenerating the data and retraining.
* **Kinematic model.** Effort is a joint-motion proxy; motor torque, link
  dynamics and obstacles are not modelled.
* **Local optimiser.** SLSQP finds local optima: from the NN start, 0.37% of
  tasks ended noticeably above the dataset label and 2.5% below it. ε_p solving
  is sensitive to its starting guess.
* **Timing** is CPU- and load-dependent; ratios are more reliable than
  absolute milliseconds.
* **Label accuracy on standard tasks** dropped ~25% when hard data was added
  (invisible after refinement).

## 10. Reproducing

```bash
.venv/bin/python data_generator.py generate --output data/generated_v3 --samples 20000 --workers 14
.venv/bin/python data_generator.py generate --output data/generated_hard --difficulty hard --samples 10000 --workers 14
.venv/bin/python jerk_pairs.py generate --v2 data/generated_v2 --v3 data/generated_v3 --output data/generated_v2_recipe_extra --workers 14
.venv/bin/python train_models.py --data data/generated_v3 --jerk-data data/generated_v2 data/generated_v2_recipe_extra --extra-data data/generated_hard --output results/hard_theta1 --seeds 5 --jobs 4 --workers 14
.venv/bin/python ik_baselines.py compare --model trained_model --data data/generated_v3 --tasks data/generated_hard --infeasible --workers 14
.venv/bin/python planner.py precheck-eval --data data/generated_v3 data/generated_hard
.venv/bin/python planner.py tolerance-eval --data data/generated_hard --workers 14
.venv/bin/python workspace_study.py --hard data/generated_hard --workers 14
```

The v2 dataset (jerky labels for the first 5,000 tasks) was produced by an
earlier generator version; `jerk_pairs.py check` confirms the current code
reproduces it exactly (300/300 tasks). The packaged planner model is in
`trained_model/`.
