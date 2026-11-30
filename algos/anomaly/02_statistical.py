# title: Statistical Anomaly Detection (Z-score, IQR, Mahalanobis)
# family: Statistical
# level: Beginner
# summary: Classic rules for flagging outliers, and where each one fails.
# idea: Z-score flags points far from the mean in standard deviations. IQR flags points beyond 1.5×IQR from the quartiles (robust). Mahalanobis distance accounts for correlation between features, catching points that are unusual in combination.
# pros: Simple and transparent | No training
# cons: Assume a distribution shape | Z-score is itself distorted by outliers
# tags: z-score, IQR, mahalanobis
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
x = np.r_[rng.normal(50, 5, 300), [85, 90, 10, 95]]
z = (x - x.mean()) / x.std()
q1, q3 = np.percentile(x, [25, 75])
iqr = q3 - q1
iqr_out = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
print(f"z-score |z|>3 flags {np.sum(abs(z) > 3)}   IQR flags {iqr_out.sum()}")

C = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 300)
C = np.r_[C, [[1.5, -1.5], [-2, 2]]]  # fine on each axis, odd in combination
mu, S = C.mean(0), np.cov(C.T)
md = np.sqrt(np.einsum("ij,jk,ik->i", C - mu, np.linalg.inv(S), C - mu))
eu = np.linalg.norm(C - mu, axis=1)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].boxplot(x, vert=False, widths=0.5)
ax[0].set_title("Boxplot (IQR rule)")
ax[1].hist(x, 40, color="#9aa0a6")
ax[1].scatter(x[abs(z) > 3], np.zeros((abs(z) > 3).sum()), color="#ea4335", zorder=3, label="|z|>3")
ax[1].legend()
ax[1].set_title("Histogram and z-score outliers")
ax[2].scatter(*C.T, c=md, cmap="viridis_r", s=14)
ax[2].scatter(*C[-2:].T, s=120, facecolors="none", edgecolors="#ea4335", lw=2)
ax[2].set_title("Mahalanobis distance (circled = anomalies)")
print(
    "Euclidean rank of the 2 planted points:",
    [int((eu > e).sum()) + 1 for e in eu[-2:]],
    " Mahalanobis rank:",
    [int((md > m).sum()) + 1 for m in md[-2:]],
)
plt.show()
