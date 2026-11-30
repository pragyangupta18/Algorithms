# title: Linear Regression
# family: Linear models
# level: Beginner
# summary: Fit a straight line (or hyperplane) by minimising squared error.
# idea: Finds weights w that minimise the sum of squared residuals. The closed-form solution is w = (XᵀX)⁻¹Xᵀy, and each weight tells you how much y changes per unit of that feature.
# pros: Fast and interpretable | No hyper-parameters | Closed-form solution
# cons: Only models linear relationships | Sensitive to outliers | Assumes constant noise variance
# complexity: O(n·d² + d³)
# tags: supervised, least squares, baseline
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

rng = np.random.default_rng(0)
X = rng.uniform(0, 10, (80, 1))
y = 2.5 * X[:, 0] + 4 + rng.normal(0, 2.5, 80)

model = LinearRegression().fit(X, y)
pred = model.predict(X)
print(f"slope     = {model.coef_[0]:.3f}  (true 2.5)")
print(f"intercept = {model.intercept_:.3f}  (true 4.0)")
print(f"R²        = {r2_score(y, pred):.3f}")
print(f"RMSE      = {mean_squared_error(y, pred) ** 0.5:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(X, y, s=22, alpha=0.7, label="data")
xs = np.linspace(0, 10, 100)[:, None]
ax[0].plot(xs, model.predict(xs), color="#ea4335", lw=2.5, label="fit")
for xi, yi, pi in zip(X[::6], y[::6], pred[::6]):
    ax[0].plot([xi[0]] * 2, [yi, pi], color="#9aa0a6", lw=1)
ax[0].set(title="Best-fit line and residuals", xlabel="x", ylabel="y")
ax[0].legend()
ax[1].scatter(pred, y - pred, s=22, alpha=0.7, color="#34a853")
ax[1].axhline(0, color="#5f6368", lw=1)
ax[1].set(title="Residuals vs prediction", xlabel="prediction", ylabel="residual")
plt.show()
