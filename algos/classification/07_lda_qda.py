# title: Linear & Quadratic Discriminant Analysis
# family: Probabilistic
# level: Intermediate
# summary: Model each class as a Gaussian; LDA shares one covariance, QDA gives each its own.
# idea: Fit a multivariate normal per class and classify by highest posterior. With a shared covariance the boundary is a line (LDA); with separate covariances it becomes a parabola/ellipse (QDA).
# pros: Closed form | Works well with small data | LDA also reduces dimensions
# cons: Assumes Gaussian classes | QDA needs more data
# complexity: O(n·d²)
# tags: gaussian, bayes, discriminant
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis as LDA,
    QuadraticDiscriminantAnalysis as QDA,
)

rng = np.random.default_rng(0)
A = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 150)
B = rng.multivariate_normal([2.5, 0], [[2, -1.2], [-1.2, 0.8]], 150)
X, y = np.r_[A, B], np.r_[np.zeros(150), np.ones(150)]
gx, gy = np.meshgrid(np.linspace(-4, 7, 250), np.linspace(-4, 4, 250))
grid = np.c_[gx.ravel(), gy.ravel()]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, M) in zip(ax, [("LDA", LDA()), ("QDA", QDA())]):
    M.fit(X, y)
    a.contourf(gx, gy, M.predict(grid).reshape(gx.shape), cmap="coolwarm", alpha=0.35)
    a.scatter(*X.T, c=y, cmap="coolwarm", edgecolor="w", s=22)
    for c in (A, B):
        vals, vecs = np.linalg.eigh(np.cov(c.T))
        ang = np.degrees(np.arctan2(*vecs[:, 1][::-1]))
        a.add_patch(Ellipse(c.mean(0), *(4 * np.sqrt(vals[::-1])), angle=ang, fill=False, lw=2))
    a.set_title(f"{name} · accuracy {M.score(X, y):.3f}")
plt.show()
