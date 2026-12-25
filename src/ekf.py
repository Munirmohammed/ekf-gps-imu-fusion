"""Extended Kalman Filter for 2D GPS + IMU localization.

State vector x = [px, py, theta, v]^T (position, heading, speed).
Prediction uses IMU (yaw rate, acceleration) through the nonlinear CTRV
motion model. Correction uses GPS (px, py) position fixes, which are linear
in the state so the measurement Jacobian is constant.
"""
import numpy as np


class EKF:
    def __init__(self, x0, P0, Q, R_gps):
        self.x = np.array(x0, dtype=float)
        self.P = np.array(P0, dtype=float)
        self.Q = np.array(Q, dtype=float)
        self.R_gps = np.array(R_gps, dtype=float)

    def predict(self, omega, accel, dt):
        px, py, theta, v = self.x

        # Nonlinear motion model (CTRV).
        px_new = px + v * np.cos(theta) * dt
        py_new = py + v * np.sin(theta) * dt
        theta_new = theta + omega * dt
        v_new = v + accel * dt

        self.x = np.array([px_new, py_new, theta_new, v_new])

        # Jacobian of the motion model w.r.t. state, evaluated at the previous state.
        F = np.array([
            [1.0, 0.0, -v * np.sin(theta) * dt, np.cos(theta) * dt],
            [0.0, 1.0,  v * np.cos(theta) * dt, np.sin(theta) * dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        self.P = F @ self.P @ F.T + self.Q

    def update_gps(self, z):
        H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        y = np.array(z) - H @ self.x
        S = H @ self.P @ H.T + self.R_gps
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ H) @ self.P
