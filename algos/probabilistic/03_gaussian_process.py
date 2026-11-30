# title: Gaussian Process Regression
# family: Bayesian
# level: Advanced
# summary: A distribution over functions: predictions come with honest error bars.
# idea: Choose a kernel k(x,x') describing how similar nearby inputs' outputs should be. Conditioning the joint Gaussian on the observed points gives a closed-form posterior mean and variance for every x. The length-scale controls wiggliness; uncertainty balloons away from data.
# pros: Calibrated uncertainty | Works with little data | Flexible via kernels
# cons: O(n³) | Kernel choice matters | Struggles in high dimensions
# complexity: O(n³)
# tags: kernel, posterior, uncertainty
import numpy as np
import matplotlib.pyplot as plt

rbf = lambda a, b, l, s=1.0: s**2 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / l**2)
rng = np.random.default_rng(2)
Xs = np.array([-4, -3, -1, 0.5, 2, 3.5])
ys = np.sin(Xs) + rng.normal(0, 0.1, 6)
xt = np.linspace(-6, 6, 200)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for a, l in zip(ax[:3], (0.4, 1.2, 3)):
    K = rbf(Xs, Xs, l) + 0.01 * np.eye(6)
    Ks = rbf(xt, Xs, l)
    Kss = rbf(xt, xt, l)
    mu = Ks @ np.linalg.solve(K, ys)
    cov = Kss - Ks @ np.linalg.solve(K, Ks.T)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    a.fill_between(xt, mu - 2 * sd, mu + 2 * sd, alpha=0.25)
    a.plot(xt, mu, lw=2)
    a.scatter(Xs, ys, color="#ea4335", zorder=3, s=40)
    for f in rng.multivariate_normal(mu, cov + 1e-8 * np.eye(200), 4):
        a.plot(xt, f, lw=0.8, alpha=0.6)
    a.set_title(f"length-scale = {l}")
prior = rng.multivariate_normal(np.zeros(200), rbf(xt, xt, 1.2) + 1e-8 * np.eye(200), 5)
for f in prior:
    ax[3].plot(xt, f, lw=1.2)
ax[3].set_title("Samples from the prior (l=1.2)")
plt.show()
