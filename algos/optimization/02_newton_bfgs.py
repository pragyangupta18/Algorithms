# title: Newton's Method & Second-Order Optimisation
# family: Second-order
# level: Intermediate
# summary: Use curvature (the Hessian) to take smarter steps than plain gradient descent.
# idea: Newton's method fits a quadratic to the loss and jumps to its minimum: x ← x − H⁻¹∇f. It converges quadratically near an optimum, in a handful of steps. Quasi-Newton methods (BFGS, L-BFGS) approximate H cheaply from gradient history.
# pros: Very fast convergence | No learning rate
# cons: Hessian is O(d²) memory and O(d³) to invert | Needs a convex neighbourhood
# tags: Newton, Hessian, BFGS, curvature
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

f = lambda p: (1 - p[0]) ** 2 + 5 * (p[1] - p[0] ** 2) ** 2
g = lambda p: np.array([-2 * (1 - p[0]) - 20 * p[0] * (p[1] - p[0] ** 2), 10 * (p[1] - p[0] ** 2)])
H = lambda p: np.array(
    [[2 - 20 * (p[1] - p[0] ** 2) + 40 * p[0] ** 2, -20 * p[0]], [-20 * p[0], 10]]
)
x0 = np.array([-1.2, 1.0])


def newton(p, n=30):
    path = [p.copy()]
    for _ in range(n):
        Hs = H(p)
        Hs = Hs + max(0, 1e-3 - np.linalg.eigvalsh(Hs).min()) * np.eye(
            2
        )  # keep it positive-definite
        p = p - np.linalg.solve(Hs, g(p))
        path.append(p.copy())
        if np.linalg.norm(g(p)) < 1e-10:
            break
    return np.array(path)


gd = [x0.copy()]
p = x0.copy()
for _ in range(300):
    p = p - 0.02 * g(p)
    gd.append(p.copy())
bf = [x0.copy()]
minimize(f, x0, jac=g, method="BFGS", callback=lambda xk: bf.append(xk.copy()))
lb = [x0.copy()]
nt = newton(x0)
gd = np.array(gd)
bf = np.array(bf)
print(
    f"iterations until converged -> Newton {len(nt) - 1}, BFGS {len(bf) - 1}, gradient descent: not converged after 300 (loss {f(gd[-1]):.4f})"
)
gx, gy = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-0.5, 3, 300))
Z = np.log1p(np.vectorize(lambda a, b: f(np.array([a, b])))(gx, gy))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].contour(gx, gy, Z, 25, cmap="Greys", alpha=0.5)
for n, p_, c in [
    ("Gradient descent (300)", gd, "#9aa0a6"),
    ("BFGS", bf, "#1a73e8"),
    ("Newton", nt, "#ea4335"),
]:
    ax[0].plot(*p_.T, "o-", ms=3, lw=1.5, color=c, label=n)
    ax[1].plot([f(q) for q in p_], color=c, lw=2, label=n)
ax[0].plot(1, 1, "k*", ms=14)
ax[0].legend()
ax[0].set_title("Optimisation paths")
ax[1].set(yscale="log", xscale="symlog", title="Loss vs iteration", xlabel="iteration")
plt.show()
