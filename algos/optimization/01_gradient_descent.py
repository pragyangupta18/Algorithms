# title: Gradient Descent Variants & Loss Landscapes
# family: Gradient-based
# level: Beginner
# summary: Batch, stochastic and mini-batch descent on a classic non-convex surface.
# idea: Gradient descent moves opposite the gradient. Learning rate too small crawls, too large diverges. On non-convex surfaces the starting point decides which minimum you reach. Stochastic noise helps escape shallow basins.
# pros: Simple | Scales | Basis of all neural network training
# cons: Local minima and saddle points | Sensitive to learning rate
# tags: gradient descent, learning rate, local minima
import numpy as np
import matplotlib.pyplot as plt

f = lambda x, y: (1 - x) ** 2 + 5 * (y - x**2) ** 2  # Rosenbrock-like valley
g = lambda x, y: np.array([-2 * (1 - x) - 20 * x * (y - x**2), 10 * (y - x**2)])
gx, gy = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-1, 3, 300))
rng = np.random.default_rng(0)


def descend(lr, steps=400, start=(-1.5, 2.2), noise=0.0, mom=0.0):
    p = np.array(start)
    v = np.zeros(2)
    path = [p.copy()]
    for _ in range(steps):
        gr = g(*p) + rng.normal(0, noise, 2)
        v = mom * v - lr * gr
        p = p + v
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 50:
            break
        path.append(p.copy())
    return np.array(path)


runs = {
    "lr=0.001 (too small)": descend(0.001),
    "lr=0.02": descend(0.02),
    "lr=0.12 (too big)": descend(0.12),
    "noisy (SGD-like)": descend(0.02, noise=2.0),
    "momentum 0.9": descend(0.004, mom=0.9),
}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].contour(gx, gy, np.log1p(f(gx, gy)), 25, cmap="Greys", alpha=0.5)
for (n, p), c in zip(runs.items(), ["#9aa0a6", "#1a73e8", "#ea4335", "#fbbc04", "#34a853"]):
    ax[0].plot(*p.T, lw=1.5, color=c, label=n)
    ax[1].plot([f(*q) for q in p], color=c, lw=2, label=n)
    print(f"{n:22s} final loss {f(*p[-1]):10.4f}  steps {len(p) - 1}")
ax[0].plot(1, 1, "k*", ms=14)
ax[0].set(xlim=(-2, 2), ylim=(-1, 3), title="Paths to the minimum (star)")
ax[0].legend(fontsize=7)
ax[1].set(yscale="log", title="Loss over steps", xlabel="step")
plt.show()
