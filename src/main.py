"""Run the GPS+IMU EKF fusion demo end-to-end and plot the results."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from simulate import generate_ground_truth, simulate_imu, simulate_gps
from ekf import EKF


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def run():
    dt = 0.01
    ground_truth, omega_profile, accel_profile, dt = generate_ground_truth(duration_s=60.0, dt=dt)
    omega_meas, accel_meas = simulate_imu(omega_profile, accel_profile)
    gps_idx, gps_xy = simulate_gps(ground_truth, dt, gps_rate_hz=1.0, gps_noise_std=3.0)
    gps_idx_set = set(gps_idx.tolist())
    gps_lookup = {int(i): gps_xy[j] for j, i in enumerate(gps_idx)}

    x0 = [0.0, 0.0, 0.0, 2.0]
    P0 = np.eye(4) * 1.0
    Q = np.diag([0.01, 0.01, 0.001, 0.05])
    R_gps = np.diag([3.0 ** 2, 3.0 ** 2])

    ekf = EKF(x0, P0, Q, R_gps)
    estimates = np.zeros((ground_truth.shape[0], 4))
    estimates[0] = ekf.x

    for k in range(1, ground_truth.shape[0]):
        ekf.predict(omega_meas[k - 1], accel_meas[k - 1], dt)
        if k in gps_idx_set:
            ekf.update_gps(gps_lookup[k])
        estimates[k] = ekf.x

    gt_xy = ground_truth[:, :2]
    est_xy = estimates[:, :2]

    gps_rmse = rmse(gt_xy[gps_idx], gps_xy)
    ekf_rmse = rmse(gt_xy, est_xy)

    print(f"GPS-only RMSE (at GPS fixes):  {gps_rmse:.3f} m")
    print(f"EKF fused RMSE (full track):   {ekf_rmse:.3f} m")
    assert ekf_rmse < gps_rmse, "EKF fusion should out-perform raw noisy GPS"

    out_dir = os.path.join(os.path.dirname(__file__), "..", "output")
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 8))
    plt.plot(gt_xy[:, 0], gt_xy[:, 1], "k-", label="Ground truth", linewidth=2)
    plt.scatter(gps_xy[:, 0], gps_xy[:, 1], c="red", s=10, alpha=0.5, label="Raw GPS fixes")
    plt.plot(est_xy[:, 0], est_xy[:, 1], "b--", label="EKF fused estimate", linewidth=1.5)
    plt.legend()
    plt.axis("equal")
    plt.title(f"GPS+IMU EKF fusion\nGPS RMSE={gps_rmse:.2f}m  EKF RMSE={ekf_rmse:.2f}m")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    out_path = os.path.join(out_dir, "trajectory.png")
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    run()
