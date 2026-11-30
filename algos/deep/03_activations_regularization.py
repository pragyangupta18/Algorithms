# title: Activations, Dropout & Weight Decay
# family: Training techniques
# level: Intermediate
# summary: See the functions that give networks non-linearity, and the tricks that stop them overfitting.
# idea: Activations (sigmoid, tanh, ReLU, GELU…) bend the straight lines of each layer. Dropout randomly silences neurons during training so no unit can rely on another. Weight decay (L2) keeps weights small. Together they close the gap between train and test accuracy.
# pros: Cheap, effective regularisation
# cons: Extra hyper-parameters | Dropout slows convergence
# tags: relu, dropout, regularisation, overfitting
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

z = np.linspace(-4, 4, 300)
acts = {
    "sigmoid": 1 / (1 + np.exp(-z)),
    "tanh": np.tanh(z),
    "ReLU": np.maximum(0, z),
    "Leaky ReLU": np.where(z > 0, z, 0.1 * z),
    "GELU": 0.5 * z * (1 + np.tanh(0.79788456 * (z + 0.044715 * z**3))),
    "Swish": z / (1 + np.exp(-z)),
}

rng = np.random.default_rng(0)
X, y = make_moons(50, noise=0.4, random_state=0)
Xte, yte = make_moons(600, noise=0.4, random_state=1)


def train(drop=0.0, wd=0.0, epochs=600, H=80, lr=0.2):
    w1 = rng.normal(0, 0.7, (2, H))
    b1 = np.zeros(H)
    w2 = rng.normal(0, 0.7, (H, 1))
    b2 = 0.0
    tr, te = [], []
    for ep in range(epochs):
        h = np.maximum(0, X @ w1 + b1)
        mask = (rng.random(h.shape) > drop) / (1 - drop) if drop else 1
        hd = h * mask
        p = 1 / (1 + np.exp(-(hd @ w2 + b2)))
        d = (p - y[:, None]) / len(y)
        gw2 = hd.T @ d + wd * w2
        db2 = d.sum()
        dh = (d @ w2.T) * mask * (h > 0)
        w1 -= lr * (X.T @ dh + wd * w1)
        b1 -= lr * dh.sum(0)
        w2 -= lr * gw2
        b2 -= lr * db2
        if ep % 3 == 0:
            pred = lambda A: (1 / (1 + np.exp(-(np.maximum(0, A @ w1 + b1) @ w2 + b2))))[:, 0] > 0.5
            tr.append((pred(X) == y).mean())
            te.append((pred(Xte) == yte).mean())
    return tr, te


runs = {
    "no regularisation": train(),
    "dropout 0.5": train(drop=0.5),
    "weight decay": train(wd=0.05),
}
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for n, v in acts.items():
    ax[0].plot(z, v, lw=2, label=n)
ax[0].set(ylim=(-1.5, 3), title="Activation functions")
ax[0].legend(fontsize=8)
for (n, (tr, te)), c in zip(runs.items(), ["#ea4335", "#34a853", "#1a73e8"]):
    ax[1].plot(tr, color=c, ls="--", alpha=0.6)
    ax[1].plot(te, color=c, label=n, lw=2)
    print(f"{n:18s} train {tr[-1]:.3f}  test {te[-1]:.3f}  gap {tr[-1] - te[-1]:+.3f}")
ax[1].set(title="Test accuracy (solid) vs train (dashed)", xlabel="epoch", ylim=(0.7, 1.01))
ax[1].legend(fontsize=8)
ax[2].bar(
    list(runs),
    [r[0][-1] - r[1][-1] for r in runs.values()],
    color=["#ea4335", "#34a853", "#1a73e8"],
)
ax[2].set_title("Generalisation gap (train - test)")
plt.show()
