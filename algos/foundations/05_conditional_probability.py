# title: Conditional Probability & Bayes' Rule
# family: Probability
# level: Beginner
# summary: Why a 99%-accurate test can still be wrong most of the time, plus Monty Hall and the birthday paradox by simulation.
# idea: P(A|B) = P(A and B) / P(B). Bayes' rule flips it: P(disease | positive) = P(positive | disease) P(disease) / P(positive). When the condition is rare, even an accurate test produces mostly false alarms. Simulation is a way to check probability answers when intuition fails.
# pros: Core of Naive Bayes and Bayesian ML | Simulation needs no algebra
# cons: Intuition is often wrong | Needs good prior estimates
# tags: Bayes, conditional probability, simulation, Monty Hall
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)

# 1. medical test: prevalence 1%, sensitivity 99%, false-positive rate 5%
prev, sens, fpr = 0.01, 0.99, 0.05
post = sens * prev / (sens * prev + fpr * (1 - prev))
N = 400_000
sick = rng.random(N) < prev
pos = np.where(sick, rng.random(N) < sens, rng.random(N) < fpr)
print(f"Bayes: P(sick | positive) = {post:.3f} | simulated = {sick[pos].mean():.3f}")
prevs = np.linspace(0.001, 0.5, 200)
posts = sens * prevs / (sens * prevs + fpr * (1 - prevs))

# 2. Monty Hall
trials = 20000
car = rng.integers(0, 3, trials)
pick = rng.integers(0, 3, trials)
stay_win = (car == pick).mean()  # switching wins exactly when the first pick was wrong
print(f"Monty Hall: stay wins {stay_win:.3f}, switch wins {1 - stay_win:.3f}")

# 3. birthday paradox
def p_shared(n):
    return 1 - np.prod((365 - np.arange(n)) / 365)


ns = np.arange(1, 61)
exact = [p_shared(n) for n in ns]
sim23 = np.mean([len(set(rng.integers(0, 365, 23))) < 23 for _ in range(5000)])
print(f"Birthday: 23 people -> exact {p_shared(23):.3f}, simulated {sim23:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
ax[0].plot(prevs, posts)
ax[0].scatter([prev], [post], color="C3", zorder=3)
ax[0].set(title="P(sick | positive) vs prevalence", xlabel="prevalence", ylabel="posterior")
ax[1].bar(["Stay", "Switch"], [stay_win, 1 - stay_win], color=["C7", "C2"])
ax[1].set(title="Monty Hall (simulated)", ylim=(0, 1))
ax[2].plot(ns, exact)
ax[2].axhline(0.5, color="C3", ls="--")
ax[2].set(title="Birthday paradox", xlabel="people in room", ylabel="P(shared birthday)")
plt.show()
