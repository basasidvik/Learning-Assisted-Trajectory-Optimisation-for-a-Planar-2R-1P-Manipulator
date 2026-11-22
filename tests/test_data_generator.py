import numpy as np

from data_generator import RobotConfig, forward_kinematics, jacobian, validate_trajectory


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
    from data_generator import GenerationConfig
    valid, metrics = validate_trajectory(trajectory, path, GenerationConfig(robot=robot, waypoints=5))
    assert valid
    assert metrics["max_tracking_error"] == 0.0
