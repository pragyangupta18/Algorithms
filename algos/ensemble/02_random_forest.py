# title: Random Forest
# family: Bagging
# level: Intermediate
# summary: Bagged trees that also pick random feature subsets at each split.
# idea: Bagging plus feature randomness decorrelates the trees even more. The forest votes, and feature importance is measured by how much each feature reduces impurity across all trees.
# pros: Strong default | Handles non-linearity | Gives feature importance
# cons: Large models | Slower predictions | Poor at extrapolation
# complexity: O(T · n log n · √d)
# tags: bagging, feature importance, trees
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import ConfusionMatrixDisplay

data = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, random_state=0, stratify=data.target)
rf = RandomForestClassifier(n_estimators=200, random_state=0, oob_score=True).fit(Xtr, ytr)
print(f"test accuracy: {rf.score(Xte, yte):.3f}   OOB: {rf.oob_score_:.3f}")

imp = rf.feature_importances_
top = np.argsort(imp)[-10:]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].barh(data.feature_names[top], imp[top], color="#34a853")
ax[0].set_title("Top-10 feature importance")
ConfusionMatrixDisplay.from_estimator(
    rf, Xte, yte, display_labels=data.target_names, ax=ax[1], colorbar=False, cmap="Blues"
)
ax[1].set_title("Confusion matrix")
ax[1].grid(False)
ns = [1, 5, 10, 25, 50, 100, 200]
cv = [
    cross_val_score(
        RandomForestClassifier(n_estimators=n, random_state=0), data.data, data.target, cv=5
    ).mean()
    for n in ns
]
ax[2].plot(ns, cv, "o-", color="#34a853")
ax[2].set(xscale="log", title="CV accuracy vs trees", xlabel="trees")
plt.tight_layout()
plt.show()
