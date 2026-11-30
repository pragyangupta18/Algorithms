# title: Gradient Boosting, Hist & Extra Trees
# family: Boosting
# level: Intermediate
# summary: Compare sklearn's modern tree ensembles on the same task.
# idea: GradientBoosting is the classic sequential method; HistGradientBoosting bins features for LightGBM-style speed; ExtraTrees chooses split thresholds at random for extra variance reduction. Compare accuracy and speed.
# pros: HistGB is very fast | Extra Trees is cheap and robust
# cons: Many hyper-parameters
# tags: lightgbm-style, histogram, extra trees
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import cross_val_score

X, y = make_classification(2500, 20, n_informative=8, n_redundant=4, flip_y=0.05, random_state=0)
models = {
    "Random Forest": RandomForestClassifier(100, random_state=0),
    "Extra Trees": ExtraTreesClassifier(100, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=0),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, random_state=0),
}
names, acc, secs = [], [], []
for n, m in models.items():
    t = time.time()
    s = cross_val_score(m, X, y, cv=4)
    dt = time.time() - t
    names.append(n)
    acc.append(s.mean())
    secs.append(dt)
    print(f"{n:24s} acc={s.mean():.3f} ± {s.std():.3f}   {dt:5.1f}s")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].barh(names, acc, color=["#34a853", "#12b5cb", "#fbbc04", "#ea4335"])
ax[0].set(xlim=(0.8, 1), title="CV accuracy")
ax[1].barh(names, secs, color=["#34a853", "#12b5cb", "#fbbc04", "#ea4335"])
ax[1].set(title="Time (s)")
plt.tight_layout()
plt.show()
