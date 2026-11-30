# title: Genetic Algorithm
# family: Evolutionary
# level: Intermediate
# summary: Evolve a population of solutions with selection, crossover and mutation.
# idea: Keep a population of candidate solutions. Select the fitter ones as parents, combine them (crossover) to produce children, randomly perturb (mutation), and repeat. Fitness improves over generations without any gradient information. Here it solves the travelling salesman problem.
# pros: No gradients needed | Works on discrete/combinatorial problems | Parallel
# cons: Many parameters | No optimality guarantee | Slow
# tags: evolution, crossover, mutation, TSP
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
N = 30
cities = rng.random((N, 2))
D = np.linalg.norm(cities[:, None] - cities[None], axis=-1)
tour_len = lambda t: D[t, np.roll(t, -1)].sum()


def crossover(a, b):
    i, j = sorted(rng.choice(N, 2, replace=False))
    child = -np.ones(N, int)
    child[i:j] = a[i:j]
    child[child < 0] = [c for c in b if c not in a[i:j]]
    return child


def mutate(t, rate=0.2):
    t = t.copy()
    if rng.random() < rate:
        i, j = sorted(rng.choice(N, 2, replace=False))
        t[i:j] = t[i:j][::-1]
    return t


pop = [rng.permutation(N) for _ in range(150)]
best_hist, mean_hist, snaps = [], [], {}
for gen in range(300):
    fit = np.array([tour_len(t) for t in pop])
    order = np.argsort(fit)
    pop = [pop[i] for i in order]
    best_hist.append(fit[order[0]])
    mean_hist.append(fit.mean())
    if gen in (0, 40, 299):
        snaps[gen] = pop[0].copy()
    elite = pop[:15]
    kids = []
    while len(kids) < 135:
        a = min((pop[i] for i in rng.integers(0, 60, 3)), key=tour_len)
        b = min((pop[i] for i in rng.integers(0, 60, 3)), key=tour_len)
        kids.append(mutate(crossover(a, b)))
    pop = elite + kids
print(f"best tour length: gen 0 = {best_hist[0]:.2f}  ->  gen 299 = {best_hist[-1]:.2f}")
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, (gen, t) in zip(ax[:3], snaps.items()):
    c = cities[np.r_[t, t[0]]]
    a.plot(*c.T, "-o", ms=4, lw=1.4)
    a.set_title(f"generation {gen}: {tour_len(t):.2f}")
    a.set(xticks=[], yticks=[])
ax[3].plot(best_hist, label="best")
ax[3].plot(mean_hist, label="population mean")
ax[3].legend()
ax[3].set(title="Fitness (tour length)", xlabel="generation")
plt.show()
