# GPS + IMU Extended Kalman Filter (EKF) Localization

A from-scratch Extended Kalman Filter that fuses noisy, low-rate GPS position
fixes with noisy, high-rate IMU readings (yaw rate + acceleration) to produce
a smoother, more accurate 2D vehicle trajectory estimate than either sensor
alone.

This is the same core idea behind real localization stacks used in
autonomous vehicles and robotics (e.g. SLAM front-ends, visual-inertial
odometry, robot navigation stacks): no single sensor is good enough on its
own — GPS is accurate but slow and can jump/drop out, IMU is fast but drifts
over time because it integrates noisy accelerations and rotation rates. A
Kalman filter combines both in a principled, optimal (for linear-Gaussian
systems) way.

## The model

State vector: `x = [px, py, theta, v]`
(position x, position y, heading, forward speed)

This is the standard **CTRV (Constant Turn-Rate and Velocity)** motion model:

```
px' = px + v * cos(theta) * dt
py' = py + v * sin(theta) * dt
theta' = theta + omega * dt      (omega = IMU-measured yaw rate)
v'  = v + a * dt                  (a = IMU-measured acceleration)
```

Because this motion model is nonlinear in `theta`, a plain (linear) Kalman
Filter doesn't apply directly — hence **Extended** KF: at every step we
linearize the motion model around the current state estimate by computing
its Jacobian `F`, and propagate the covariance `P` through that linearized
model (`src/ekf.py::predict`).

GPS directly measures `(px, py)`, which is already linear in the state, so
the measurement update (`src/ekf.py::update_gps`) is a standard linear
Kalman update with measurement matrix `H = [[1,0,0,0],[0,1,0,0]]`.

## Why this isn't just "GPS smoothing"

- Between GPS fixes (simulated at 1 Hz), the filter still updates its
  estimate 100x/sec purely from IMU integration — so it tracks fast
  heading/speed changes GPS alone would miss or lag behind.
- When a GPS fix does arrive, it pulls the IMU-drifted estimate back toward
  ground truth, bounding the long-term drift that pure IMU dead-reckoning
  would otherwise accumulate.
- The covariance matrix `P` is the filter's own real-time confidence
  estimate — it determines automatically (via the Kalman gain `K`) how much
  to trust the new GPS fix vs. the existing estimate, instead of a fixed
  weighted average.

## Example output

![EKF fused trajectory vs raw GPS](output/trajectory.png)

## Running it

```bash
pip install -r requirements.txt
python src/main.py
```

This generates a synthetic S-curve ground-truth trajectory, simulates noisy
IMU and GPS sensors from it, runs the EKF, prints the RMSE of raw GPS vs. the
fused estimate, and saves a comparison plot to `output/trajectory.png`.

```bash
python tests/test_ekf.py
```

runs two checks: that the fused estimate's error is lower than raw GPS error
on an independent random seed, and that the filter's covariance matrix never
becomes non-positive-semi-definite (a common real-world EKF bug when the
Jacobian or noise matrices are set up incorrectly).

## What's simulated vs. real

Everything here (`src/simulate.py`) is synthetic data, generated to have
realistic noise characteristics (GPS ~3m std-dev position noise at 1 Hz;
IMU gyro/accelerometer noise at 100 Hz) — there's no real sensor hardware
involved. The filter itself (`src/ekf.py`) is the real, general-purpose
part: it would work unchanged on real logged GPS/IMU data (e.g. from an
Android phone's sensors, or a u-blox GPS + MPU6050 IMU pair), given the same
input format.

## Possible extensions

- Swap the measurement model for a camera-based position estimate (visual
  odometry) instead of GPS, to explore visual-inertial fusion.
- Add a second IMU-only "dead reckoning" trace to the plot to make the
  GPS-drift-correction effect even more visible.
- Move to an Unscented Kalman Filter (UKF) or a particle filter and compare
  accuracy/robustness against this EKF on the same synthetic data.
