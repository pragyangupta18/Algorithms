# title: Simulated Annealing & Particle Swarm
# family: Metaheuristics
# level: Intermediate
# summary: Two nature-inspired global optimisers racing across a landscape full of traps.
# idea: Simulated annealing accepts worse moves with probability exp(−Δ/T) while the "temperature" T cools, letting it escape local minima early and settle later. Particle swarm moves many particles that are attracted to their own best position and the swarm's best, balancing exploration and exploitation.
# pros: Escape local minima | No gradients | Easy to implement
# cons: No guarantees | Parameters (cooling, inertia) need tuning
# tags: annealing, swarm, global optimisation, Rastrigin
import numpy as np
import matplotlib.pyplot as plt

f = (
    lambda p: 20
    + p[..., 0] ** 2
    + p[..., 1] ** 2
    - 10 * (np.cos(2 * np.pi * p[..., 0]) + np.cos(2 * np.pi * p[..., 1]))
)  # Rastrigin
rng = np.random.default_rng(1)
# ---- simulated annealing
x = np.array([4.0, 4.0])
fx = f(x)
T = 10.0
sa, sa_best = [x.copy()], [fx]
for it in range(4000):
    cand = np.clip(x + rng.normal(0, 0.5, 2), -5.12, 5.12)
    fc = f(cand)
    if fc < fx or rng.random() < np.exp(-(fc - fx) / T):
        x, fx = cand, fc
    T *= 0.999
    sa.append(x.copy())
    sa_best.append(min(sa_best[-1], fx))
# ---- particle swarm
n = 30
pos = rng.uniform(-5.12, 5.12, (n, 2))
vel = np.zeros((n, 2))
pb = pos.copy()
pbf = f(pos)
gb = pb[pbf.argmin()].copy()
pso_best = []
swarm = {}
for it in range(120):
    vel = 0.72 * vel + 1.5 * rng.random((n, 2)) * (pb - pos) + 1.5 * rng.random((n, 2)) * (gb - pos)
    pos = np.clip(pos + vel, -5.12, 5.12)
    v = f(pos)
    imp = v < pbf
    pb[imp] = pos[imp]
    pbf[imp] = v[imp]
    gb = pb[pbf.argmin()].copy()
    pso_best.append(pbf.min())
    if it in (0, 15, 119):
        swarm[it] = pos.copy()
sa = np.array(sa)
print(
    f"SA best {sa_best[-1]:.4f} at {sa[np.argmin([f(s) for s in sa])].round(2)} | PSO best {pso_best[-1]:.4f} at {gb.round(2)}  (global minimum = 0 at [0, 0])"
)
gx, gy = np.meshgrid(np.linspace(-5.12, 5.12, 300), np.linspace(-5.12, 5.12, 300))
Z = f(np.dstack([gx, gy]))
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].contourf(gx, gy, Z, 30, cmap="viridis_r", alpha=0.7)
ax[0].plot(*sa[::10].T, "w-", lw=0.7)
ax[0].plot(*sa[-1], "r*", ms=14)
ax[0].set_title("Simulated annealing path")
ax[1].contourf(gx, gy, Z, 30, cmap="viridis_r", alpha=0.7)
for (it, p), c in zip(swarm.items(), ["#fbbc04", "#ea4335", "white"]):
    ax[1].scatter(*p.T, s=14, color=c, label=f"iter {it}")
ax[1].legend(fontsize=7)
ax[1].set_title("Particle swarm")
ax[2].plot(sa_best, label="annealing")
ax[2].set(title="Best value", xlabel="iteration")
ax[2].set_yscale("symlog")
ax[3].plot(pso_best, color="#ea4335")
ax[3].set(title="PSO best value", xlabel="iteration")
ax[3].set_yscale("symlog")
plt.show()
