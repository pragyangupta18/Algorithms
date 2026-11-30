# title: Monte Carlo, Random Walks & Cellular Automata
# family: Simulation
# level: Beginner
# summary: Use randomness to compute answers (π), model diffusion, and grow complexity from simple rules.
# idea: Monte Carlo estimates quantities by random sampling; error shrinks as 1/√n. A random walk's distance from the origin grows like √steps, which is diffusion. Conway's Game of Life updates a grid with four simple neighbour rules yet produces gliders and oscillators.
# pros: Simple, general, parallel
# cons: Slow convergence | Pseudo-randomness quality
# tags: Monte Carlo, random walk, game of life, simulation
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

rng = np.random.default_rng(0)
pts = rng.random((4000, 2))
inside = (pts**2).sum(1) < 1
est = 4 * np.cumsum(inside) / np.arange(1, len(pts) + 1)
print(f"π estimate with {len(pts)} points: {est[-1]:.4f}  (error {abs(est[-1] - np.pi):.4f})")
walks = np.cumsum(rng.choice([-1, 1], (2, 2000, 400)), axis=2)
steps = np.arange(1, 401)
rms = np.sqrt((walks**2).sum(0).mean(0))
life = np.zeros((40, 40), int)
life[1:4, 1:4] = [[0, 1, 0], [0, 0, 1], [1, 1, 1]]
life[20:23, 10:13] = [[1, 1, 1], [1, 0, 0], [0, 1, 0]]
life[15, 25:28] = 1
kernel = np.ones((3, 3))
kernel[1, 1] = 0
frames = {0: life.copy()}
for g in range(1, 61):
    n = convolve2d(life, kernel, mode="same", boundary="wrap")
    life = ((n == 3) | ((life == 1) & (n == 2))).astype(int)
    if g in (10, 30, 60):
        frames[g] = life.copy()
fig, ax = plt.subplots(2, 4, figsize=(15, 7))
ax[0, 0].scatter(*pts[inside].T, s=2, color="#34a853")
ax[0, 0].scatter(*pts[~inside].T, s=2, color="#ea4335")
ax[0, 0].set(title="Points inside the quarter circle", aspect="equal")
ax[0, 1].plot(est)
ax[0, 1].axhline(np.pi, color="k", ls="--")
ax[0, 1].set(title="Estimate of π converges", xlabel="samples")
for w in walks[:, :1, :].transpose(1, 0, 2):
    ax[0, 2].plot(*w, lw=0.8)
for k in range(1, 6):
    ax[0, 2].plot(*walks[:, k, :], lw=0.8)
ax[0, 2].set_title("2-D random walks")
ax[0, 3].plot(steps, rms, label="simulated")
ax[0, 3].plot(steps, np.sqrt(steps) * np.sqrt(2), "--", label="√(2·steps)")
ax[0, 3].legend()
ax[0, 3].set_title("Distance grows like √t")
for a, (g, f) in zip(ax[1], frames.items()):
    a.imshow(f, cmap="Greys")
    a.set(title=f"Game of Life, generation {g}", xticks=[], yticks=[])
    a.grid(False)
plt.tight_layout()
plt.show()
