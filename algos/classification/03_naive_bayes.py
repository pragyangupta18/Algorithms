# title: Naive Bayes
# family: Probabilistic
# level: Beginner
# summary: Apply Bayes' rule assuming features are independent given the class.
# idea: P(class | x) ∝ P(class) · Π P(xᵢ | class). Gaussian Naive Bayes models each feature per class with a bell curve. The independence assumption is wrong but works surprisingly well.
# pros: Extremely fast | Works with little data | Great for text
# cons: Independence assumption | Probabilities poorly calibrated
# complexity: O(n·d)
# tags: bayes, probability, text
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score

iris = load_iris()
X, y = iris.data[:, 2:], iris.target
nb = GaussianNB().fit(X, y)
print("CV accuracy:", cross_val_score(GaussianNB(), iris.data, y, cv=5).mean().round(3))
print("class priors:", nb.class_prior_.round(3))

gx, gy = np.meshgrid(np.linspace(0.5, 7.5, 250), np.linspace(0, 3, 250))
Z = nb.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].contourf(gx, gy, Z, cmap="Set2", alpha=0.5)
for c in range(3):
    ax[0].scatter(*X[y == c].T, s=28, label=iris.target_names[c], edgecolor="w")
    mu, var = nb.theta_[c], nb.var_[c]
    t = np.linspace(0, 2 * np.pi, 100)
    ax[0].plot(
        mu[0] + 2 * np.sqrt(var[0]) * np.cos(t),
        mu[1] + 2 * np.sqrt(var[1]) * np.sin(t),
        "k--",
        lw=1,
    )
ax[0].set(
    title="Decision regions (axis-aligned Gaussians)", xlabel="petal length", ylabel="petal width"
)
ax[0].legend()
xs = np.linspace(0, 8, 300)
for c in range(3):
    mu, var = nb.theta_[c, 0], nb.var_[c, 0]
    ax[1].plot(
        xs,
        np.exp(-((xs - mu) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var),
        lw=2,
        label=iris.target_names[c],
    )
ax[1].set(title="P(petal length | class)", xlabel="petal length")
ax[1].legend()
plt.show()
