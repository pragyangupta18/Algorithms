# title: Gradient Boosting from Scratch
# family: Boosting
# level: Intermediate
# summary: Each tree fits the residual errors of the ensemble so far, gradient descent in function space.
# idea: Start with the mean. Repeatedly fit a small tree to the residuals (the negative gradient of squared loss) and add a shrunken copy (learning rate) to the model. Many small corrections build a flexible fit.
# pros: Top accuracy on tabular data | Flexible loss functions
# cons: Sequential training | Sensitive to hyper-parameters | Can overfit
# complexity: O(T · tree cost)
# tags: boosting, residuals, XGBoost ancestor
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 10, 150))[:, None]
y = np.sin(X[:, 0]) * 2 + 0.3 * X[:, 0] + rng.normal(0, 0.35, 150)
xs = np.linspace(0, 10, 400)[:, None]


def boost(lr, n, depth=2):
    f0 = y.mean()
    pred = np.full(len(y), f0)
    trees = []
    loss = []
    for _ in range(n):
        t = DecisionTreeRegressor(max_depth=depth).fit(X, y - pred)
        pred += lr * t.predict(X)
        trees.append(t)
        loss.append(((y - pred) ** 2).mean())
    return lambda Z: f0 + lr * sum(t.predict(Z) for t in trees), loss


fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
for a, n in zip(ax[:3], (1, 10, 100)):
    f, _ = boost(0.1, n)
    a.scatter(X, y, s=10, color="#9aa0a6")
    a.plot(xs, f(xs), color="#ea4335", lw=2)
    a.set_title(f"{n} trees, lr=0.1")
for lr in (0.02, 0.1, 0.5):
    ax[3].plot(boost(lr, 150)[1], label=f"lr={lr}")
ax[3].set(title="Training loss", xlabel="boosting round", yscale="log")
ax[3].legend()
plt.show()
