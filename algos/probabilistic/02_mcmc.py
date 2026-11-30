# title: MCMC: Metropolis-Hastings
# family: Sampling
# level: Advanced
# summary: Draw samples from a distribution you can only evaluate up to a constant.
# idea: Propose a random move from the current point. Accept it with probability min(1, p(new)/p(old)); otherwise stay. The chain's visited points converge to samples from p. Step size matters: too small explores slowly, too large gets rejected.
# pros: Works for any unnormalised density | Foundation of Bayesian computation
# cons: Samples are correlated | Needs burn-in and tuning | Slow in high dimensions
# tags: MCMC, sampling, burn-in, acceptance rate
import numpy as np
import matplotlib.pyplot as plt


def log_p(x):  # banana-shaped target
    return -0.5 * (x[0] ** 2 / 4 + (x[1] - 0.25 * x[0] ** 2) ** 2)


def chain(step, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.array([4.0, 4.0])
    out, acc = [x.copy()], 0
    for _ in range(n):
        prop = x + rng.normal(0, step, 2)
        if np.log(rng.random()) < log_p(prop) - log_p(x):
            x, acc = prop, acc + 1
        out.append(x.copy())
    return np.array(out), acc / n


fig, ax = plt.subplots(2, 3, figsize=(14, 7))
gx, gy = np.meshgrid(np.linspace(-7, 7, 200), np.linspace(-3, 12, 200))
Z = np.exp(np.vectorize(lambda a, b: log_p(np.array([a, b])))(gx, gy))
for j, step in enumerate((0.1, 1.2, 8)):
    ch, a = chain(step)
    ax[0, j].contour(gx, gy, Z, 8, cmap="Greys", alpha=0.5)
    ax[0, j].plot(*ch[:300].T, "-", lw=0.6, color="#1a73e8", alpha=0.6)
    ax[0, j].scatter(*ch[500:].T, s=2, color="#ea4335", alpha=0.3)
    ax[0, j].set_title(f"step={step}  acceptance={a:.0%}")
    ax[1, j].plot(ch[:, 0], lw=0.5)
    ax[1, j].set(title="trace of x₁", xlabel="iteration")
    print(f"step {step:>4}: acceptance {a:.0%}, mean {ch[500:].mean(0).round(2)}")
plt.tight_layout()
plt.show()
