# title: Bayesian Inference (Beta-Binomial & Linear Regression)
# family: Bayesian
# level: Intermediate
# summary: Start with a prior, observe data, end with a posterior, and see uncertainty shrink.
# idea: Bayes' rule: posterior ∝ likelihood × prior. For coin flips a Beta prior is conjugate, so the posterior is simply Beta(α+heads, β+tails). Bayesian linear regression gives a distribution over lines; the band narrows where there is more data.
# pros: Quantifies uncertainty | Incorporates prior knowledge | Works with little data
# cons: Priors are subjective | Non-conjugate models need MCMC
# tags: prior, posterior, conjugate, credible interval
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(0)
p_true = 0.7
flips = rng.random(100) < p_true
x = np.linspace(0, 1, 400)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for n, c in zip((0, 3, 10, 30, 100), plt.cm.Blues(np.linspace(0.3, 1, 5))):
    h = flips[:n].sum()
    ax[0].plot(x, stats.beta(1 + h, 1 + n - h).pdf(x), color=c, lw=2, label=f"n={n}")
ax[0].axvline(p_true, color="#ea4335", ls="--")
ax[0].legend()
ax[0].set_title("Posterior of coin bias p (uniform prior)")
post = stats.beta(1 + flips.sum(), 1 + 100 - flips.sum())
lo, hi = post.interval(0.95)
print(
    f"posterior mean {post.mean():.3f}, 95% credible interval [{lo:.3f}, {hi:.3f}]  (true p = {p_true})"
)
xs = rng.uniform(-3, 3, 12)
ys = 1.5 * xs - 0.5 + rng.normal(0, 1, 12)
sigma2, tau2 = 1.0, 4.0
Phi = np.c_[np.ones_like(xs), xs]
S = np.linalg.inv(Phi.T @ Phi / sigma2 + np.eye(2) / tau2)
m = S @ Phi.T @ ys / sigma2
grid = np.linspace(-4, 4, 100)
Pg = np.c_[np.ones_like(grid), grid]
ws = rng.multivariate_normal(m, S, 40)
for w in ws:
    ax[1].plot(grid, Pg @ w, color="#1a73e8", alpha=0.15)
ax[1].plot(grid, Pg @ m, "k", lw=2)
ax[1].scatter(xs, ys, color="#ea4335", zorder=3)
ax[1].set_title("Bayesian linear regression: lines from the posterior")
sd = np.sqrt(np.einsum("ij,jk,ik->i", Pg, S, Pg) + sigma2)
ax[2].fill_between(grid, Pg @ m - 2 * sd, Pg @ m + 2 * sd, alpha=0.25)
ax[2].plot(grid, Pg @ m, lw=2)
ax[2].scatter(xs, ys, color="#ea4335", zorder=3)
ax[2].set_title("Predictive ±2σ (wider away from data)")
plt.show()
