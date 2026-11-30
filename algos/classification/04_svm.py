# title: Support Vector Machine
# family: Kernel methods
# level: Intermediate
# summary: Find the boundary with the widest possible margin; use kernels for curves.
# idea: SVM picks the hyperplane that maximises the gap between classes; only the points on the margin (support vectors) matter. The kernel trick maps data into a space where a curved boundary becomes linear.
# pros: Effective in high dimensions | Memory efficient | Flexible kernels
# cons: Slow for n > 50k | No native probabilities | Sensitive to C and γ
# complexity: O(n²–n³)
# tags: margin, kernel trick, support vectors
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.svm import SVC

X, y = make_circles(200, noise=0.12, factor=0.45, random_state=0)
gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 250), np.linspace(-1.6, 1.6, 250))
grid = np.c_[gx.ravel(), gy.ravel()]

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (kernel, kw) in zip(ax, [("linear", {}), ("poly", {"degree": 3}), ("rbf", {"gamma": 2})]):
    clf = SVC(kernel=kernel, C=2, **kw).fit(X, y)
    D = clf.decision_function(grid).reshape(gx.shape)
    a.contourf(gx, gy, D, 20, cmap="coolwarm", alpha=0.5)
    a.contour(gx, gy, D, [-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
    a.scatter(*X.T, c=y, cmap="coolwarm", edgecolor="w", s=26)
    a.scatter(*clf.support_vectors_.T, s=90, facecolors="none", edgecolors="k")
    a.set_title(f"{kernel} kernel · acc {clf.score(X, y):.2f} · {len(clf.support_)} SV")
plt.show()
