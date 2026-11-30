# title: Multi-Armed Bandits
# family: Bandits
# level: Beginner
# summary: Explore vs exploit: pull slot-machine arms to find the best one with the fewest losses.
# idea: Each arm has an unknown payout. ε-greedy mostly pulls the best-looking arm but explores randomly with probability ε. UCB adds an optimism bonus for rarely tried arms. Thompson sampling draws from each arm's posterior and plays the best draw. Regret measures what you lost by not knowing the best arm.
# pros: Simple | Strong theory | Used in A/B testing and ads
# cons: Ignores state/context | Assumes stationary arms
# tags: exploration, UCB, thompson sampling, regret
import numpy as np
import matplotlib.pyplot as plt

true_p = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.45])
K = len(true_p)
T = 2000
runs = 100


def play(policy, seed):
    rng = np.random.default_rng(seed)
    n = np.zeros(K)
    s = np.zeros(K)
    regret = np.zeros(T)
    a_ = np.ones(K)
    b_ = np.ones(K)
    for t in range(T):
        if policy == "greedy":
            a = n.argmin() if t < K else (s / np.maximum(n, 1)).argmax()
        elif policy == "eps-greedy":
            a = rng.integers(K) if rng.random() < 0.1 else (s / np.maximum(n, 1)).argmax()
        elif policy == "UCB":
            a = t if t < K else (s / n + np.sqrt(2 * np.log(t + 1) / n)).argmax()
        else:
            a = (rng.beta(a_, b_)).argmax()
        r = rng.random() < true_p[a]
        n[a] += 1
        s[a] += r
        a_[a] += r
        b_[a] += 1 - r
        regret[t] = true_p.max() - true_p[a]
    return np.cumsum(regret)


pol = ["greedy", "eps-greedy", "UCB", "thompson"]
res = {p: np.mean([play(p, s) for s in range(runs)], 0) for p in pol}
for p, r in res.items():
    print(f"{p:11s} cumulative regret after {T} pulls: {r[-1]:.1f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for p, r in res.items():
    ax[0].plot(r, lw=2, label=p)
ax[0].set(title=f"Cumulative regret (avg of {runs} runs)", xlabel="pull")
ax[0].legend()
ax[1].bar(range(K), true_p, color=["#34a853" if p == true_p.max() else "#9aa0a6" for p in true_p])
ax[1].set(title="True arm probabilities", xlabel="arm")
plt.show()
