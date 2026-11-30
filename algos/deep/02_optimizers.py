# title: Optimisers: SGD, Momentum, RMSProp, Adam
# family: Training techniques
# level: Intermediate
# summary: Race four optimisers across a tricky loss landscape and watch how they behave.
# idea: SGD steps along the gradient. Momentum accumulates a velocity so it rolls through ravines. RMSProp divides by a running average of squared gradients so each parameter gets its own step size. Adam combines momentum with RMSProp plus bias correction.
# pros: Adam is a robust default | Momentum smooths noise
# cons: Adam may generalise slightly worse | Learning rate still matters
# tags: optimizers, adam, momentum, learning rate
import numpy as np
import matplotlib.pyplot as plt


def f(p):
    return 0.05 * p[0] ** 2 + 2 * p[1] ** 2 + 0.6 * np.sin(2 * p[0]) * np.sin(2 * p[1]) * 0


def grad(p):
    return np.array([0.1 * p[0], 4 * p[1]])


def run(name, lr, steps=60):
    p = np.array([-9.0, 2.5])
    m = np.zeros(2)
    v = np.zeros(2)
    path = [p.copy()]
    for t in range(1, steps + 1):
        g = grad(p)
        if name == "SGD":
            p = p - lr * g
        elif name == "Momentum":
            m = 0.9 * m + g
            p = p - lr * m
        elif name == "RMSProp":
            v = 0.9 * v + 0.1 * g**2
            p = p - lr * g / (np.sqrt(v) + 1e-8)
        elif name == "Adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g**2
            p = p - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        path.append(p.copy())
    return np.array(path)


cfg = {"SGD": 0.4, "Momentum": 0.12, "RMSProp": 0.4, "Adam": 0.6}
paths = {n: run(n, lr) for n, lr in cfg.items()}
gx, gy = np.meshgrid(np.linspace(-10, 3, 200), np.linspace(-3, 3, 200))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].contour(gx, gy, f(np.array([gx, gy])), 25, cmap="Greys", alpha=0.6)
for (n, p), c in zip(paths.items(), ["#9aa0a6", "#fbbc04", "#34a853", "#ea4335"]):
    ax[0].plot(*p.T, "o-", ms=2.5, lw=1.5, color=c, label=n)
    ax[1].plot([f(q) for q in p], color=c, label=n, lw=2)
ax[0].legend()
ax[0].set_title("Trajectories on an elongated valley")
ax[1].set(yscale="log", title="Loss per step", xlabel="step")
for n, p in paths.items():
    print(f"{n:9s} final loss {f(p[-1]):.5f}")
plt.show()
