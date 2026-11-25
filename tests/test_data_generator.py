import csv

import numpy as np

from data_generator import (
    GenerationConfig, RobotConfig, forward_kinematics, generate_candidate, generate_dataset,
    inspect_dataset, jacobian, rest_accelerations, time_scaling, validate_trajectory,
)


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
