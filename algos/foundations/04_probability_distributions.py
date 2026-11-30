# title: Probability Distributions & the Central Limit Theorem
# family: Probability
# level: Beginner
# summary: The common distributions, the law of large numbers and why averages look bell-shaped.
# idea: A distribution says how likely each outcome is. Bernoulli/Binomial count successes, Poisson counts rare events, Normal models sums of many small effects. The Law of Large Numbers says a sample mean converges to the true mean; the Central Limit Theorem says the mean of many independent draws is approximately Normal, whatever the original shape.
# pros: Basis of statistics and ML losses | CLT justifies confidence intervals
# cons: Real data often violates independence | Heavy tails break the CLT's speed
# tags: distributions, CLT, law of large numbers, sampling
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(0)
fig, ax = plt.subplots(2, 3, figsize=(14, 7))

# 1. familiar distributions
k = np.arange(0, 21)
ax[0, 0].bar(k - 0.2, stats.binom.pmf(k, 20, 0.3), 0.4, label="Binomial(20, .3)")
ax[0, 0].bar(k + 0.2, stats.poisson.pmf(k, 4), 0.4, label="Poisson(4)")
ax[0, 0].set_title("Discrete: Binomial and Poisson")
ax[0, 0].legend()
x = np.linspace(-4, 8, 400)
ax[0, 1].plot(x, stats.norm.pdf(x, 0, 1), label="Normal(0,1)")
ax[0, 1].plot(x, stats.expon.pdf(x, scale=1.5), label="Exponential")
ax[0, 1].plot(x, stats.gamma.pdf(x, 3, scale=1), label="Gamma(3)")
ax[0, 1].set_title("Continuous densities")
ax[0, 1].legend()

# 2. law of large numbers: running mean of a die
rolls = rng.integers(1, 7, 5000)
running = np.cumsum(rolls) / np.arange(1, 5001)
ax[0, 2].plot(running)
ax[0, 2].axhline(3.5, color="C3", ls="--")
ax[0, 2].set(title="Law of large numbers (die mean -> 3.5)", xlabel="rolls", xscale="log")
print(f"die mean after 10 rolls {running[9]:.2f}, after 5000 rolls {running[-1]:.3f}")

# 3. CLT: means of a very skewed distribution (exponential) become Normal
for col, n in zip(range(3), [1, 5, 50]):
    means = rng.exponential(1.0, (20000, n)).mean(axis=1)
    ax[1, col].hist(means, 60, density=True, alpha=0.7)
    xs = np.linspace(means.min(), means.max(), 300)
    ax[1, col].plot(xs, stats.norm.pdf(xs, 1, 1 / np.sqrt(n)), "C3", lw=2)
    ax[1, col].set_title(f"Mean of n={n} exponentials")
    print(f"n={n:2d}: skewness of sample mean = {stats.skew(means):.2f}")
plt.tight_layout()
plt.show()
