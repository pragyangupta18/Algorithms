# title: Ridge, Lasso & Elastic Net
# family: Regularised linear models
# level: Intermediate
# summary: Penalise large weights to fight over-fitting and select features.
# idea: Ridge adds λ·Σw² (shrinks weights), Lasso adds λ·Σ|w| (drives some weights to exactly zero), Elastic Net mixes both. The coefficient path shows how weights shrink as λ grows.
# pros: Handles correlated features | Lasso performs feature selection | Reduces variance
# cons: Needs tuning λ | Features must be scaled | Lasso is unstable with correlated features
# complexity: O(n·d²)
# tags: regularisation, feature selection, L1, L2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

X, y, coef = make_regression(
    n_samples=120, n_features=12, n_informative=4, noise=15, coef=True, random_state=0
)
X = StandardScaler().fit_transform(X)
alphas = np.logspace(-2, 2.5, 40)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for a, (name, Model) in zip(
    ax,
    [
        ("Ridge (L2)", Ridge),
        ("Lasso (L1)", Lasso),
        ("Elastic Net", lambda alpha: ElasticNet(alpha=alpha, l1_ratio=0.5)),
    ],
):
    path = np.array([Model(alpha=al).fit(X, y).coef_ for al in alphas])
    for j in range(X.shape[1]):
        a.plot(alphas, path[:, j], lw=2 if coef[j] else 1, alpha=1 if coef[j] else 0.5)
    a.set(xscale="log", title=name, xlabel="λ (penalty strength)")
ax[0].set_ylabel("coefficient")
plt.show()

lasso = Lasso(alpha=3).fit(X, y)
print("true non-zero features :", np.flatnonzero(coef))
print("lasso (λ=3) kept       :", np.flatnonzero(lasso.coef_))
