# title: Decision Tree & KNN Regression
# family: Non-parametric
# level: Beginner
# summary: Piece-wise constant fits that make no assumption about the shape of the curve.
# idea: A regression tree recursively splits x and predicts the mean of each leaf. KNN predicts the mean of the k nearest training targets. Both adapt to any shape but can be jagged or noisy.
# pros: No assumptions on shape | Handles non-linearity | Easy to explain (tree)
# cons: Cannot extrapolate | Trees overfit when deep | KNN slow at prediction time
# complexity: Tree O(n log n · d) · KNN O(n) per query
# tags: non-parametric, trees, instance-based
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(3)
X = np.sort(rng.uniform(0, 10, 100))[:, None]
y = np.sin(X[:, 0]) + 0.3 * X[:, 0] + rng.normal(0, 0.3, 100)
xs = np.linspace(0, 10, 400)[:, None]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for d in (2, 5, None):
    ax[0].plot(
        xs,
        DecisionTreeRegressor(max_depth=d, random_state=0).fit(X, y).predict(xs),
        lw=2,
        label=f"max_depth={d}",
    )
ax[0].scatter(X, y, s=12, color="#9aa0a6")
ax[0].set_title("Decision tree regression")
ax[0].legend()
for k in (1, 10, 40):
    ax[1].plot(xs, KNeighborsRegressor(k).fit(X, y).predict(xs), lw=2, label=f"k={k}")
ax[1].scatter(X, y, s=12, color="#9aa0a6")
ax[1].set_title("KNN regression")
ax[1].legend()
plt.show()
