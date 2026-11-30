# title: AdaBoost from Scratch
# family: Boosting
# level: Intermediate
# summary: Focus on the mistakes: each new stump gets a larger weight on points the last ones got wrong.
# idea: Start with equal sample weights. Fit a decision stump, compute its weighted error ε, give it a vote α = ½ ln((1-ε)/ε), and up-weight the misclassified points. The final prediction is the sign of the weighted vote.
# pros: Simple and effective | Few hyper-parameters | Boosts weak learners
# cons: Sensitive to noisy labels and outliers | Sequential
# complexity: O(T · n · d)
# tags: boosting, weak learners, from scratch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.tree import DecisionTreeClassifier

X, y01 = make_circles(250, noise=0.12, factor=0.5, random_state=3)
y = 2 * y01 - 1
w = np.full(len(y), 1 / len(y))
stumps, alphas, history = [], [], []
T = 30
for t in range(T):
    s = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
    pred = s.predict(X)
    err = w[pred != y].sum()
    a = 0.5 * np.log((1 - err) / max(err, 1e-10))
    w *= np.exp(-a * y * pred)
    w /= w.sum()
    stumps.append(s)
    alphas.append(a)
    history.append((np.sign(sum(al * st.predict(X) for al, st in zip(alphas, stumps))) == y).mean())
print(f"training accuracy after {T} stumps: {history[-1]:.3f}")

gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 200), np.linspace(-1.6, 1.6, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, n in zip(ax[:3], (1, 5, T)):
    Z = np.sign(sum(al * st.predict(grid) for al, st in zip(alphas[:n], stumps[:n]))).reshape(
        gx.shape
    )
    a.contourf(gx, gy, Z, cmap="coolwarm", alpha=0.4)
    a.scatter(*X.T, c=y, cmap="coolwarm", s=np.clip(w * len(y) * 12, 8, 150), edgecolor="w")
    a.set_title(f"{n} stump{'s' if n > 1 else ''} (dot size = weight)")
ax[3].plot(range(1, T + 1), history, "o-", ms=3)
ax[3].set(title="Training accuracy", xlabel="round")
plt.show()
