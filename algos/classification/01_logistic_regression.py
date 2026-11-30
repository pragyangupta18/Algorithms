# title: Logistic Regression
# family: Linear models
# level: Beginner
# summary: Squash a linear score through a sigmoid to get class probabilities.
# idea: Computes z = w·x + b and p = 1/(1+e^-z). Trained by minimising log-loss. The decision boundary is the line where p = 0.5. Despite its name it is a classifier.
# pros: Probabilistic output | Interpretable weights | Fast, strong baseline
# cons: Linear boundary only | Needs feature scaling for best results
# complexity: O(n·d) per iteration
# tags: supervised, probability, sigmoid
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=1.2,
    random_state=4,
)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
clf = LogisticRegression().fit(Xtr, ytr)
print(f"test accuracy: {clf.score(Xte, yte):.3f}")
print("weights:", clf.coef_[0].round(3), " bias:", clf.intercept_.round(3))

gx, gy = np.meshgrid(
    np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
    np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200),
)
P = clf.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cs = ax[0].contourf(gx, gy, P, 20, cmap="coolwarm", alpha=0.65)
ax[0].contour(gx, gy, P, [0.5], colors="k", linewidths=2)
ax[0].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="w", s=35)
plt.colorbar(cs, ax=ax[0], label="P(class 1)")
ax[0].set_title("Probability map and boundary")
z = np.linspace(-7, 7, 200)
ax[1].plot(z, 1 / (1 + np.exp(-z)), lw=2.5)
ax[1].axhline(0.5, color="#9aa0a6", ls="--")
ax[1].set(title="Sigmoid function", xlabel="z = w·x + b", ylabel="p")
plt.show()
