# title: Polynomial Regression
# family: Linear models
# level: Beginner
# summary: Bend the line by adding powers of x as features. Watch under- and over-fitting.
# idea: Expands x into [x, x², x³, …] then runs ordinary linear regression. Low degree underfits, high degree memorises noise. Validation error reveals the sweet spot.
# pros: Captures curves with a linear solver | Easy to understand bias vs variance
# cons: Explodes at the edges | Needs degree selection | Many features for multi-dim input
# complexity: O(n·d²) with d = degree
# tags: supervised, overfitting, bias-variance
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(1)
X = np.sort(rng.uniform(-3, 3, 60))[:, None]
y = np.sin(X[:, 0]) * 2 + rng.normal(0, 0.4, 60)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, random_state=0)

xs = np.linspace(-3, 3, 300)[:, None]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(Xtr, ytr, s=22, label="train")
ax[0].scatter(Xte, yte, s=22, color="#ea4335", label="test")
degrees = range(1, 16)
tr_err, te_err = [], []
for d in degrees:
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(Xtr, ytr)
    tr_err.append(mean_squared_error(ytr, m.predict(Xtr)))
    te_err.append(mean_squared_error(yte, m.predict(Xte)))
    if d in (1, 4, 14):
        ax[0].plot(xs, m.predict(xs), lw=2, label=f"degree {d}")
ax[0].set(ylim=(-4, 4), title="Different degrees on the same data")
ax[0].legend()
ax[1].plot(degrees, tr_err, "o-", label="train MSE")
ax[1].plot(degrees, te_err, "o-", label="test MSE")
ax[1].set(yscale="log", xlabel="degree", ylabel="MSE", title="Bias-variance trade-off")
ax[1].legend()
best = degrees[int(np.argmin(te_err))]
print(f"best degree on test set: {best}")
plt.show()
