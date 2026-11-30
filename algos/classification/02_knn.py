# title: K-Nearest Neighbours
# family: Instance-based
# level: Beginner
# summary: Classify a point by majority vote of its k closest training points.
# idea: There is no training step: KNN stores the data. To predict, find the k nearest points and vote. Small k gives jagged, noisy boundaries; large k gives smooth ones that may blur classes.
# pros: Zero training | Naturally multi-class | Flexible boundaries
# cons: Slow prediction | Suffers in high dimensions | Needs scaled features
# complexity: O(n·d) per query (brute force)
# tags: lazy learner, distance, non-parametric
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X, y = make_moons(200, noise=0.3, random_state=1)
gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
grid = np.c_[gx.ravel(), gy.ravel()]

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, k in zip(ax[:3], (1, 15, 80)):
    clf = KNeighborsClassifier(k).fit(X, y)
    a.contourf(gx, gy, clf.predict(grid).reshape(gx.shape), cmap="coolwarm", alpha=0.4)
    a.scatter(*X.T, c=y, cmap="coolwarm", edgecolor="w", s=28)
    a.set_title(f"k = {k}")
ks = range(1, 60, 2)
cv = [cross_val_score(KNeighborsClassifier(k), X, y, cv=5).mean() for k in ks]
ax[3].plot(ks, cv, "o-", ms=4)
ax[3].set(title="5-fold CV accuracy vs k", xlabel="k")
print(f"best k = {list(ks)[int(np.argmax(cv))]}  (accuracy {max(cv):.3f})")
plt.show()
