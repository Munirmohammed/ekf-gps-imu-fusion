import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from simulate import generate_ground_truth, simulate_imu, simulate_gps
from ekf import EKF


def test_ekf_outperforms_raw_gps():
    dt = 0.01
    ground_truth, omega_profile, accel_profile, dt = generate_ground_truth(duration_s=30.0, dt=dt, seed=42)
    omega_meas, accel_meas = simulate_imu(omega_profile, accel_profile, seed=43)
    gps_idx, gps_xy = simulate_gps(ground_truth, dt, gps_rate_hz=1.0, gps_noise_std=3.0, seed=44)
    gps_lookup = {int(i): gps_xy[j] for j, i in enumerate(gps_idx)}

    ekf = EKF([0.0, 0.0, 0.0, 2.0], np.eye(4), np.diag([0.01, 0.01, 0.001, 0.05]), np.diag([9.0, 9.0]))
    estimates = np.zeros((ground_truth.shape[0], 4))
    estimates[0] = ekf.x

    for k in range(1, ground_truth.shape[0]):
        ekf.predict(omega_meas[k - 1], accel_meas[k - 1], dt)
        if k in gps_lookup:
            ekf.update_gps(gps_lookup[k])
        estimates[k] = ekf.x

    gt_xy = ground_truth[:, :2]
    est_xy = estimates[:, :2]

    gps_rmse = np.sqrt(np.mean(np.sum((gt_xy[gps_idx] - gps_xy) ** 2, axis=1)))
    ekf_rmse = np.sqrt(np.mean(np.sum((gt_xy - est_xy) ** 2, axis=1)))

    assert ekf_rmse < gps_rmse


def test_covariance_stays_positive_semi_definite():
    ekf = EKF([0.0, 0.0, 0.0, 1.0], np.eye(4), np.diag([0.01, 0.01, 0.001, 0.05]), np.diag([9.0, 9.0]))
    for _ in range(200):
        ekf.predict(0.05, 0.1, 0.01)
        ekf.update_gps([ekf.x[0] + 0.1, ekf.x[1] - 0.1])
        eigvals = np.linalg.eigvalsh(ekf.P)
        assert np.all(eigvals > -1e-8)


if __name__ == "__main__":
    test_ekf_outperforms_raw_gps()
    test_covariance_stays_positive_semi_definite()
    print("All tests passed.")
