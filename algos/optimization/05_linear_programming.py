# title: Linear Programming & Constrained Optimisation
# family: Constrained
# level: Intermediate
# summary: Maximise profit subject to resource limits, and see the feasible region and optimum.
# idea: A linear program optimises a linear objective over a region cut out by linear inequalities. The feasible region is a convex polygon and the optimum is always at a vertex. The simplex method walks from vertex to vertex; interior-point methods cut through the middle.
# pros: Global optimum guaranteed | Fast solvers | Huge range of applications
# cons: Only linear relationships | Integer variables make it NP-hard
# tags: LP, simplex, feasible region, duality
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog, minimize

# maximise 40x + 30y (profit)  s.t. machine hours, labour hours, material, minimum demand
c = [-40, -30]
A = [[1, 1], [2, 1], [1, 3], [-1, 0]]
b = [40, 70, 90, -5]
res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * 2, method="highs")
print(f"optimal plan: x={res.x[0]:.2f}, y={res.x[1]:.2f}  profit = {-res.fun:.1f}")
print("binding constraints (slack≈0):", [i + 1 for i, s in enumerate(res.slack) if abs(s) < 1e-6])

xs = np.linspace(0, 50, 400)
X, Y = np.meshgrid(xs, xs)
feas = (X + Y <= 40) & (2 * X + Y <= 70) & (X + 3 * Y <= 90) & (X >= 5)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].imshow(feas, extent=(0, 50, 0, 50), origin="lower", cmap="Blues", alpha=0.35)
for (a1, a2), bb, n in zip(A[:3], b[:3], ["machine", "labour", "material"]):
    ax[0].plot(xs, (bb - a1 * xs) / a2, label=n)
ax[0].axvline(5, color="k", ls="--", label="min demand")
for k in (800, 1000, -res.fun):
    ax[0].plot(xs, (k - 40 * xs) / 30, ":", color="#ea4335", alpha=0.6)
ax[0].plot(*res.x, "r*", ms=16, label="optimum")
ax[0].set(
    xlim=(0, 50),
    ylim=(0, 50),
    title="Feasible region and profit contours",
    xlabel="product x",
    ylabel="product y",
)
ax[0].legend(fontsize=7)
ax[0].grid(False)
f = lambda p: (p[0] - 3) ** 2 + (p[1] - 2) ** 2
cons = {
    "type": "ineq",
    "fun": lambda p: 2 - p[0] ** 2 - p[1] ** 2,
}  # stay inside circle radius sqrt(2)
r = minimize(f, [0, 0], constraints=cons)
t = np.linspace(0, 2 * np.pi, 200)
gx, gy = np.meshgrid(np.linspace(-2, 4, 200), np.linspace(-2, 3.5, 200))
ax[1].contour(gx, gy, (gx - 3) ** 2 + (gy - 2) ** 2, 15, cmap="Greys", alpha=0.6)
ax[1].fill(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t), alpha=0.2)
ax[1].plot(3, 2, "k*", ms=12, label="unconstrained min")
ax[1].plot(*r.x, "r*", ms=14, label="constrained min")
ax[1].legend()
ax[1].set_aspect("equal")
ax[1].set_title("Non-linear constraint: closest point in a disk")
plt.tight_layout()
plt.show()
