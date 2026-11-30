# title: Statistical Hypothesis Testing & A/B Tests
# family: Statistics
# level: Beginner
# summary: Decide whether a difference is real or just noise: t-tests, p-values, power and bootstrap.
# idea: Assume no effect (null hypothesis), compute how surprising the observed data would be (p-value). Small p → reject the null. But a p-value is not the probability the null is true, and power (chance of detecting a real effect) depends on sample size. Bootstrap resamples data to get confidence intervals without formulas.
# pros: Principled decisions under uncertainty
# cons: Easy to misuse (p-hacking, multiple comparisons)
# tags: t-test, p-value, power, bootstrap, A/B testing
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(1)
A = rng.normal(100, 15, 80)
B = rng.normal(106, 15, 80)
t, p = stats.ttest_ind(A, B, equal_var=False)
u = stats.mannwhitneyu(A, B).pvalue
d = (B.mean() - A.mean()) / np.sqrt((A.var(ddof=1) + B.var(ddof=1)) / 2)
b_samples = rng.choice(B, (1000, 80)).mean(1) - rng.choice(A, (1000, 80)).mean(1)
boots = b_samples.tolist()
ci = np.percentile(boots, [2.5, 97.5])
print(f"Welch t = {t:.2f}, p = {p:.4f} | Mann-Whitney p = {u:.4f} | Cohen's d = {d:.2f}")
print(f"mean difference {B.mean() - A.mean():.2f}, bootstrap 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]")


def power(n, delta=6, sd=15, sims=100):
    s1 = rng.normal(0, sd, (sims, n))
    s2 = rng.normal(delta, sd, (sims, n))
    return np.mean(stats.ttest_ind(s1, s2, axis=1).pvalue < 0.05)


ns = [10, 20, 40, 80, 160, 320]
pw = [power(n) for n in ns]
s0a = rng.normal(0, 1, (300, 30))
s0b = rng.normal(0, 1, (300, 30))
fp = np.mean(stats.ttest_ind(s0a, s0b, axis=1).pvalue < 0.05)
print(f"false-positive rate when there is NO effect: {fp:.3f} (should be ≈ 0.05)")

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].hist(A, 20, alpha=0.6, label="A")
ax[0].hist(B, 20, alpha=0.6, label="B")
ax[0].legend()
ax[0].set_title(f"Two groups (p={p:.3f})")
ax[1].hist(boots, 40, color="#34a853")
ax[1].axvline(0, color="k", ls="--")
ax[1].axvspan(*ci, alpha=0.15)
ax[1].set_title("Bootstrap of mean difference")
x = np.linspace(-4, 4, 300)
ax[2].plot(x, stats.t(158).pdf(x))
ax[2].fill_between(x, stats.t(158).pdf(x), where=abs(x) > abs(t), color="#ea4335", alpha=0.5)
ax[2].set_title("p-value = shaded tail area")
ax[3].plot(ns, pw, "o-")
ax[3].axhline(0.8, color="#9aa0a6", ls="--")
ax[3].set(
    xscale="log", title="Power vs sample size (effect=6)", xlabel="n per group", ylabel="power"
)
plt.show()
