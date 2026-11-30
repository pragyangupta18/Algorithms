# title: Support Vector Regression
# family: Kernel methods
# level: Intermediate
# summary: Fit a tube around the data; only points outside the tube matter.
# idea: SVR ignores errors smaller than ε and penalises larger ones linearly. Points on or outside the tube become support vectors. With an RBF kernel it fits smooth non-linear curves.
# pros: Robust to outliers | Works with kernels | Good in high dimensions
# cons: Slow on large data | Needs C, ε, γ tuning | Hard to interpret
# complexity: O(n²–n³)
# tags: kernel, margin, epsilon-tube
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR

rng = np.random.default_rng(2)
X = np.sort(rng.uniform(0, 8, 70))[:, None]
y = np.sin(X[:, 0]) + rng.normal(0, 0.2, 70)
y[[10, 40]] += 2.5  # outliers

xs = np.linspace(0, 8, 300)[:, None]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for a, (C, eps, g) in zip(ax, [(1, 0.1, 0.5), (10, 0.1, 2), (100, 0.3, 0.5)]):
    m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=g).fit(X, y)
    p = m.predict(xs)
    a.fill_between(xs[:, 0], p - eps, p + eps, color="#1a73e8", alpha=0.15, label="ε-tube")
    a.plot(xs, p, color="#1a73e8", lw=2)
    a.scatter(X, y, s=16, color="#9aa0a6")
    a.scatter(
        X[m.support_],
        y[m.support_],
        s=40,
        facecolors="none",
        edgecolors="#ea4335",
        label="support vectors",
    )
    a.set_title(f"C={C}, ε={eps}, γ={g}  ({len(m.support_)} SV)")
ax[0].legend(loc="lower left")
plt.show()
