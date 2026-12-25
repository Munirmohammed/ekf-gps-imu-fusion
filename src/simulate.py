"""Synthetic ground-truth trajectory and noisy IMU/GPS sensor generator.

Vehicle model: constant-turn-rate-and-velocity (CTRV), state = [x, y, theta, v].
IMU runs at a high rate and reports (yaw_rate, accel). GPS runs at a low rate
and reports noisy (x, y) position fixes. This mirrors a real outdoor
localization setup where IMU gives fast but drifting motion estimates and GPS
gives slow but drift-free absolute position fixes.
"""
import numpy as np


def generate_ground_truth(duration_s=60.0, dt=0.01, seed=0):
    rng = np.random.default_rng(seed)
    n = int(duration_s / dt)
    state = np.zeros((n, 4))  # x, y, theta, v
    state[0] = [0.0, 0.0, 0.0, 2.0]

    # Piecewise yaw-rate / acceleration profile so the path isn't a straight line.
    omega_profile = 0.15 * np.sin(2 * np.pi * np.arange(n) * dt / 20.0)
    accel_profile = 0.3 * np.sin(2 * np.pi * np.arange(n) * dt / 35.0 + 1.0)

    for k in range(1, n):
        x, y, theta, v = state[k - 1]
        omega = omega_profile[k - 1]
        a = accel_profile[k - 1]
        x_new = x + v * np.cos(theta) * dt
        y_new = y + v * np.sin(theta) * dt
        theta_new = theta + omega * dt
        v_new = max(0.1, v + a * dt)
        state[k] = [x_new, y_new, theta_new, v_new]

    return state, omega_profile, accel_profile, dt


def simulate_imu(omega_profile, accel_profile, gyro_noise_std=0.02, accel_noise_std=0.15, seed=1):
    rng = np.random.default_rng(seed)
    omega_meas = omega_profile + rng.normal(0, gyro_noise_std, size=omega_profile.shape)
    accel_meas = accel_profile + rng.normal(0, accel_noise_std, size=accel_profile.shape)
    return omega_meas, accel_meas


def simulate_gps(ground_truth, dt, gps_rate_hz=1.0, gps_noise_std=3.0, seed=2):
    """Return (gps_timestep_indices, noisy_xy) at the given GPS update rate."""
    rng = np.random.default_rng(seed)
    step = max(1, int(round(1.0 / gps_rate_hz / dt)))
    idx = np.arange(0, ground_truth.shape[0], step)
    noisy_xy = ground_truth[idx, :2] + rng.normal(0, gps_noise_std, size=(len(idx), 2))
    return idx, noisy_xy
