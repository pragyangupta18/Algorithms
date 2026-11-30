# title: Kalman Filter
# family: Sequential
# level: Advanced
# summary: Track a moving object from noisy sensor readings by blending prediction with measurement.
# idea: Alternate predict (use the motion model to forecast state and grow uncertainty) and update (compute the Kalman gain K = P·Hᵀ/(H·P·Hᵀ+R) and correct with the measurement). The result is the optimal linear estimate when noise is Gaussian.
# pros: Optimal for linear-Gaussian systems | Real-time, O(1) memory
# cons: Needs a good model | Linear only (use EKF/UKF otherwise)
# tags: state estimation, tracking, gain, GPS
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
T = 80
dt = 1.0
F = np.array([[1, dt], [0, 1]])
H = np.array([[1, 0]])
Q = np.diag([0.01, 0.05])
Rn = np.array([[9.0]])
x = np.array([0.0, 1.0])
truth, meas = [], []
for t in range(T):
    x = F @ x + rng.multivariate_normal([0, 0], Q)
    truth.append(x.copy())
    meas.append(H @ x + rng.normal(0, 3))
truth = np.array(truth)
meas = np.array(meas)[:, 0]
m = np.array([0.0, 0.0])
P = np.eye(2) * 10
est, sd, gain = [], [], []
for z in meas:
    m = F @ m
    P = F @ P @ F.T + Q  # predict
    S = H @ P @ H.T + Rn
    K = P @ H.T / S  # update
    m = m + (K * (z - H @ m)).ravel()
    P = (np.eye(2) - K @ H) @ P
    est.append(m.copy())
    sd.append(np.sqrt(P[0, 0]))
    gain.append(K[0, 0])
est = np.array(est)
sd = np.array(sd)
rmse = lambda a: np.sqrt(((a - truth[:, 0]) ** 2).mean())
print(f"RMSE raw measurements {rmse(meas):.2f}  ->  Kalman estimate {rmse(est[:, 0]):.2f}")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].scatter(range(T), meas, s=10, color="#9aa0a6", label="measurements")
ax[0].plot(truth[:, 0], "g", lw=2, label="truth")
ax[0].plot(est[:, 0], "r", lw=2, label="Kalman")
ax[0].fill_between(range(T), est[:, 0] - 2 * sd, est[:, 0] + 2 * sd, color="r", alpha=0.15)
ax[0].legend()
ax[0].set_title("Position")
ax[1].plot(truth[:, 1], "g", lw=2, label="true velocity")
ax[1].plot(est[:, 1], "r", lw=2, label="estimated (never measured!)")
ax[1].legend()
ax[1].set_title("Hidden velocity")
ax[2].plot(gain, lw=2)
ax[2].set(title="Kalman gain → trust in measurement", xlabel="step")
plt.show()
