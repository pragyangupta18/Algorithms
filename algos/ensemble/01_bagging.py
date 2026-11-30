# title: Bagging
# family: Bagging
# level: Intermediate
# summary: Train many models on bootstrap resamples and average them to cut variance.
# idea: Each tree sees a random sample (with replacement) of the data. Individual trees are noisy and overfit, but their errors are partly independent, so the average is much more stable.
# pros: Reduces variance | Parallelisable | Built-in out-of-bag error estimate
# cons: Less interpretable | Does not reduce bias
# complexity: O(T · tree cost)
# tags: bootstrap, variance reduction, ensemble
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

X, y = make_moons(300, noise=0.35, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
single = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
bag = BaggingClassifier(
    DecisionTreeClassifier(), n_estimators=100, oob_score=True, random_state=0
).fit(Xtr, ytr)
print(f"single tree test acc : {single.score(Xte, yte):.3f}")
print(f"bagging test acc     : {bag.score(Xte, yte):.3f}")
print(f"bagging OOB estimate : {bag.oob_score_:.3f}")

gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
grid = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, (name, m) in zip(ax[:2], [("Single deep tree", single), ("Bagging of 100 trees", bag)]):
    a.contourf(gx, gy, m.predict(grid).reshape(gx.shape), cmap="coolwarm", alpha=0.4)
    a.scatter(*Xtr.T, c=ytr, cmap="coolwarm", edgecolor="w", s=22)
    a.set_title(f"{name}  (test {m.score(Xte, yte):.2f})")
ns = [1, 2, 5, 10, 20, 50, 100, 200]
acc = [
    BaggingClassifier(DecisionTreeClassifier(), n_estimators=n, random_state=0)
    .fit(Xtr, ytr)
    .score(Xte, yte)
    for n in ns
]
ax[2].plot(ns, acc, "o-")
ax[2].set(xscale="log", title="Accuracy vs number of trees", xlabel="trees")
plt.show()
