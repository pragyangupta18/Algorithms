# title: Stacking & Voting
# family: Stacking
# level: Intermediate
# summary: Blend very different models, and let a meta-learner decide how to trust each one.
# idea: Voting averages predictions (hard votes or probabilities). Stacking trains a meta-model on out-of-fold predictions from base models, so it learns where each is strong. Diversity among base models is what makes it work.
# pros: Often beats every single member | Mixes model families
# cons: More complex | Risk of leakage if not cross-validated
# tags: meta-learner, blending, voting
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.ensemble import StackingClassifier, VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score

X, y = make_moons(400, noise=0.35, random_state=2)
base = [
    ("svm", SVC(probability=True, random_state=0)),
    ("knn", KNeighborsClassifier(9)),
    ("rf", RandomForestClassifier(60, random_state=0)),
    ("nb", GaussianNB()),
]
models = dict(base)
models["Voting (soft)"] = VotingClassifier(base, voting="soft")
models["Stacking"] = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5)
scores = {n: cross_val_score(m, X, y, cv=5).mean() for n, m in models.items()}
for n, s in scores.items():
    print(f"{n:14s} {s:.3f}")

stack = models["Stacking"].fit(X, y)
gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
Z = stack.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].barh(list(scores), list(scores.values()), color=["#9aa0a6"] * 4 + ["#fbbc04", "#34a853"])
ax[0].set(xlim=(0.8, 0.95), title="5-fold CV accuracy")
ax[1].contourf(gx, gy, Z, 20, cmap="coolwarm", alpha=0.6)
ax[1].scatter(*X.T, c=y, cmap="coolwarm", edgecolor="w", s=20)
ax[1].set_title("Stacked model probability")
plt.show()
