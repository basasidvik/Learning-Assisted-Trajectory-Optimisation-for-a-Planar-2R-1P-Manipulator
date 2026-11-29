import csv

import numpy as np

from data_generator import (
    GenerationConfig, RobotConfig, forward_kinematics, generate_candidate, generate_dataset,
    inspect_dataset, jacobian, rest_accelerations, rest_jerks, time_scaling, trajectory_cost,
    trajectory_cost_and_gradient, validate_trajectory,
)


def test_cost_gradient_matches_finite_difference():
    cfg = GenerationConfig()
    rng = np.random.default_rng(0)
    # Includes a short second link so the conditioning penalty is active.
    q = np.column_stack((np.linspace(0.3, 1.1, 8), np.linspace(-1.2, 0.4, 8), np.linspace(0.09, 0.5, 8)))
    q += rng.normal(0, 0.01, q.shape)
    _, gradient = trajectory_cost_and_gradient(q, cfg.robot, cfg.weights)
    numerical = np.zeros_like(q)
    step = 1e-6
    for index in np.ndindex(q.shape):
        offset = np.zeros_like(q)
        offset[index] = step
        numerical[index] = (trajectory_cost(q + offset, cfg.robot, cfg.weights) -
                            trajectory_cost(q - offset, cfg.robot, cfg.weights)) / (2 * step)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-8)


def test_theta1_completion_lies_exactly_on_the_path():
    from train_models import complete_from_theta1
    robot = RobotConfig()
    rng = np.random.default_rng(1)
    q = np.column_stack((rng.uniform(-2, 2, 12), rng.uniform(-2, 2, 12), rng.uniform(0.1, 0.65, 12)))
    path = forward_kinematics(q, robot.l1)[None]
    completed = complete_from_theta1(q[None, :, 0], path, robot.l1, q[None, 0, 1])[0]
    np.testing.assert_allclose(forward_kinematics(completed, robot.l1), path[0], atol=1e-12)
    # A perturbed theta1 still lands exactly on the path (the redundant direction).
    shifted = complete_from_theta1(q[None, :, 0] + 0.05, path, robot.l1, q[None, 0, 1])[0]
    np.testing.assert_allclose(forward_kinematics(shifted, robot.l1), path[0], atol=1e-12)


def test_refinement_falls_back_to_ik_and_reports_infeasible(monkeypatch):
    import data_generator
    import train_models
    cfg = GenerationConfig(waypoints=21)
    record = next(r for r in (generate_candidate(a, cfg) for a in range(1, 20)) if r["kind"] == "accepted")
    path, q_start = record["path_xy"], record["q_start"]
    proposal = record["q_trajectory"]
    real_solve = data_generator.solve_trajectory

    # 1. Refinement from the NN proposal fails -> IK fallback is used and succeeds.
    def fail_from_proposal(path_xy, qs, qg, c, initial=None, **kwargs):
        return (None, {"reason": "forced"}) if initial is not None else real_solve(path_xy, qs, qg, c, **kwargs)
    monkeypatch.setattr(data_generator, "solve_trajectory", fail_from_proposal)
    q, info = train_models.refine_with_fallback(path, q_start, proposal, cfg)
    assert q is not None and info["source"] == "ik" and info["fallback_used"]
    assert validate_trajectory(q, path, cfg, q_start)[0]

    # 2. Both attempts fail -> infeasible is reported, never the raw proposal.
    monkeypatch.setattr(data_generator, "solve_trajectory", lambda *a, **k: (None, {"reason": "forced"}))
    q, info = train_models.refine_with_fallback(path, q_start, proposal, cfg)
    assert q is None and info["source"] == "none"

    # 3. Normal case: the proposal refines directly, no fallback.
    monkeypatch.setattr(data_generator, "solve_trajectory", real_solve)
    q, info = train_models.refine_with_fallback(path, q_start, proposal, cfg)
    assert q is not None and info["source"] == "nn" and not info["fallback_used"]


def test_proposal_term_pulls_solution_towards_proposal():
    from data_generator import solve_trajectory
    cfg = GenerationConfig(waypoints=21)
    record = next(r for r in (generate_candidate(a, cfg) for a in range(1, 20)) if r["kind"] == "accepted")
    path, q_start, optimum = record["path_xy"], record["q_start"], record["q_trajectory"]
    # A feasible-but-different proposal: the optimum with theta1 shifted along the redundant direction.
    from train_models import complete_from_theta1
    shift = 0.03 * np.sin(np.linspace(0, np.pi, 21))
    proposal = complete_from_theta1((optimum[:, 0] + shift)[None], path[None], cfg.robot.l1,
                                    optimum[None, 0, 1])[0]
    scale = np.asarray(cfg.robot.q_scale)
    distance = lambda q: float(np.sqrt(np.mean(((q - proposal) * scale) ** 2)))
    q0, _ = solve_trajectory(path, q_start, q_start, cfg, initial=proposal)
    q1, _ = solve_trajectory(path, q_start, q_start, cfg, initial=proposal, proposal=proposal, proposal_weight=10.0)
    assert q0 is not None and q1 is not None
    assert validate_trajectory(q1, path, cfg, q_start)[0]          # hard constraints still hold
    assert distance(q1) < 0.5 * distance(q0)                       # stays closer to the proposal
    assert trajectory_cost(q1, cfg.robot, cfg.weights) >= trajectory_cost(q0, cfg.robot, cfg.weights) - 1e-9


def test_conventional_ik_tracks_the_path():
    from ik_baselines import resolved_rate_ik
    cfg = GenerationConfig(waypoints=21)
    record = next(r for r in (generate_candidate(a, cfg) for a in range(1, 20)) if r["kind"] == "accepted")
    path, q_start = record["path_xy"], record["q_start"]
    plain = resolved_rate_ik(path, q_start, cfg.robot)
    nulled = resolved_rate_ik(path, q_start, cfg.robot, null_space_gain=0.05)
    for q in (plain, nulled):
        np.testing.assert_allclose(q[0], q_start)
        assert np.max(np.linalg.norm(forward_kinematics(q, cfg.robot.l1) - path, axis=1)) < 1e-6
    # The null-space term only moves along the redundant direction: same path, different joints.
    assert np.max(np.abs(plain - nulled)) > 1e-4


def test_reachability_certificate():
    from data_generator import reachable_waypoints
    robot = RobotConfig()
    rng = np.random.default_rng(3)
    q_min, q_max, *_ = robot.arrays()
    inside = forward_kinematics(rng.uniform(q_min, q_max, (50, 3)), robot.l1)
    assert reachable_waypoints(inside, robot).all()
    too_far = np.array([[robot.l1 + q_max[2] + 0.01, 0.0]])  # beyond full extension
    assert not reachable_waypoints(too_far, robot).any()


def test_hard_dataset_is_labelled_and_inspectable(tmp_path):
    out = tmp_path / "hard"
    cfg = GenerationConfig(samples=6, waypoints=11, max_attempts=40, difficulty="hard")
    generate_dataset(out, cfg)
    with (out / "detour_labels.csv").open(newline="") as handle:
        labels = list(csv.DictReader(handle))
    with (out / "samples.csv").open(newline="") as handle:
        samples = list(csv.DictReader(handle))
    assert len(samples) == 6
    assert {r["category"] for r in labels} <= {"direct_ok", "needs_detour", "unreachable_path", "no_solution_found"}
    accepted = [r for r in labels if r["sample_id"]]
    assert len(accepted) == 6 and all(r["category"] in ("direct_ok", "needs_detour") for r in accepted)
    # Failed attempts must keep their labels too (empty sample_id is not a half-written row).
    from data_generator import _persist_failure, DatasetFiles, generate_candidate as candidate
    failed = {"attempt": 999, "path_family": "line", "kind": "solver_failure", "solver": {"reason": "forced"},
              "q_start": np.array([0.1, 0.2, 0.3]), "path_xy": np.zeros((11, 2)) + [0.4, 0.1],
              "detour": {"category": "no_solution_found", "direct_ik_valid": False, "unreachable_waypoints": 0}}
    _persist_failure(DatasetFiles(out), failed, cfg)
    from data_generator import _read_rows, DETOUR_COLUMNS
    rows, damaged = _read_rows(out / "detour_labels.csv", DETOUR_COLUMNS)
    assert not damaged and any(r["attempt"] == "999" for r in rows)


def test_precheck_rejects_unreachable_path_before_solving():
    from planner import feasibility_precheck
    robot = RobotConfig()
    cfg = GenerationConfig(waypoints=21)
    record = next(r for r in (generate_candidate(a, cfg) for a in range(1, 20)) if r["kind"] == "accepted")
    ok = feasibility_precheck(record["path_xy"], robot)
    assert ok["possibly_feasible"] and ok["unreachable_waypoints"] == []
    path = record["path_xy"].copy()
    path[10] = [2.0, 0.0]  # far outside the workspace
    bad = feasibility_precheck(path, robot)
    assert not bad["possibly_feasible"] and bad["unreachable_waypoints"] == [10]


def _path_just_outside_reach(overshoot: float, n: int = 21):
    """Arc near full extension whose middle bulges `overshoot` metres beyond the outer reach."""
    robot = RobotConfig()
    q_start = np.array([0.3, 0.0, 0.66])
    radius0 = float(np.linalg.norm(forward_kinematics(q_start, robot.l1)))
    s = time_scaling(n)
    reach = robot.l1 + robot.q_max[2]
    radius = radius0 + (reach + overshoot - radius0) * np.sin(np.pi * s)
    angle = 0.3 + 0.3 * s
    return robot, q_start, np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))


def test_permitted_deviation_solves_slightly_unreachable_path():
    from data_generator import workspace_distance
    from planner import solve_with_tolerance
    robot, q_start, path = _path_just_outside_reach(0.003)
    cfg = GenerationConfig(waypoints=len(path))
    assert 0.0025 < workspace_distance(path, robot).max() < 0.0035
    q, info = solve_with_tolerance(path, q_start, cfg, 0.005)
    assert q is not None and info["approximate"] and info["max_deviation_mm"] <= 5.0 + 1e-6
    deviation = np.linalg.norm(forward_kinematics(q, robot.l1) - path, axis=1).max()
    assert deviation <= 0.005 + 1e-9
    # A tolerance smaller than the distance to the workspace is infeasible for certain.
    q, info = solve_with_tolerance(path, q_start, cfg, 0.001)
    assert q is None and info["source"] == "precheck"


def test_workspace_study_point_analysis():
    from workspace_study import analyse_points
    robot = RobotConfig()
    points = np.array([[0.0, 0.0],      # dead zone at the base (theta2 cannot fold back)
                       [2.0, 0.0],      # beyond full extension
                       [0.9, 0.3]])     # ordinary reachable point
    result = analyse_points((points, robot, 801))
    assert list(result["reachable"]) == [False, False, True]
    assert result["redundancy_width"][2] > 0.1 and result["branches"][2] >= 1
    assert 1.0 <= result["best_kappa"][2] <= result["worst_kappa"][2]


def test_rest_jerks_are_zero_for_a_stationary_robot():
    q = np.repeat(np.array([[0.2, -0.4, 0.35]]), 6, axis=0)
    assert rest_jerks(q, 0.1).shape == (7, 3)
    assert np.all(rest_jerks(q, 0.1) == 0.0)


def test_analytical_jacobian_matches_finite_difference():
    robot = RobotConfig()
    q = np.array([0.35, -0.7, 0.42])
    step = 1e-7
    numerical = np.column_stack([
        (forward_kinematics(q + np.eye(3)[i] * step, robot.l1) -
         forward_kinematics(q - np.eye(3)[i] * step, robot.l1)) / (2 * step)
        for i in range(3)
    ])
    np.testing.assert_allclose(jacobian(q, robot.l1), numerical, rtol=1e-6, atol=1e-7)


def test_validator_accepts_stationary_feasible_trajectory():
    robot = RobotConfig()
    q = np.array([0.2, -0.4, 0.35])
    trajectory = np.repeat(q[None, :], 5, axis=0)
    path = forward_kinematics(trajectory, robot.l1)
    valid, metrics = validate_trajectory(trajectory, path, GenerationConfig(robot=robot, waypoints=5))
    assert valid
    assert metrics["max_tracking_error"] == 0.0


def test_time_scaling_starts_and_ends_at_rest():
    s = time_scaling(31)
    assert s[0] == 0.0 and s[-1] == 1.0
    # Minimum-jerk profile: first and last steps are far smaller than the middle step.
    steps = np.diff(s)
    assert steps[0] < 0.01 * steps.max() and steps[-1] < 0.01 * steps.max()


def test_validator_rejects_abrupt_start_from_rest():
    cfg = GenerationConfig(waypoints=4)
    q = np.array([[0.0, 0.5, 0.3], [0.2, 0.5, 0.3], [0.4, 0.5, 0.3], [0.6, 0.5, 0.3]])
    # 0.2 rad per 0.1 s step from standstill => 20 rad/s^2 > 14 rad/s^2.
    assert abs(rest_accelerations(q, cfg.robot.dt)[0, 0] - 20.0) < 1e-9
    valid, metrics = validate_trajectory(q, forward_kinematics(q, cfg.robot.l1), cfg)
    assert not valid
    assert metrics["max_boundary_acceleration_ratio"] > 1.0


def test_candidate_is_rest_to_rest_with_optimised_goal():
    cfg = GenerationConfig(waypoints=21)
    record = next(r for r in (generate_candidate(a, cfg) for a in range(1, 20)) if r["kind"] == "accepted")
    q = record["q_trajectory"]
    np.testing.assert_allclose(q[0], record["q_start"], atol=0)
    np.testing.assert_allclose(forward_kinematics(q[-1], cfg.robot.l1), record["path_xy"][-1], atol=1e-5)
    a_max = np.array(cfg.robot.a_max)
    assert np.all(np.abs(rest_accelerations(q, cfg.robot.dt)) <= a_max + cfg.constraint_tolerance)


def test_generate_writes_csv_and_inspect_passes(tmp_path):
    out = tmp_path / "data"
    generate_dataset(out, GenerationConfig(samples=2, waypoints=11, max_attempts=50))
    with (out / "samples.csv").open(newline="") as handle:
        samples = list(csv.DictReader(handle))
    with (out / "trajectories.csv").open(newline="") as handle:
        waypoints = list(csv.DictReader(handle))
    assert [s["sample_id"] for s in samples] == ["1", "2"]
    assert len(waypoints) == 22
    assert inspect_dataset(out)
    # Resuming with the same settings adds samples without duplicating ids.
    generate_dataset(out, GenerationConfig(samples=3, waypoints=11, max_attempts=50))
    with (out / "samples.csv").open(newline="") as handle:
        assert [s["sample_id"] for s in csv.DictReader(handle)] == ["1", "2", "3"]
    assert inspect_dataset(out)
