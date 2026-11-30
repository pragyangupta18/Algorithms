# title: SARSA vs Q-Learning (Cliff Walking)
# family: Value-based
# level: Intermediate
# summary: On-policy vs off-policy: one learns the safe path, the other the optimal-but-risky one.
# idea: Q-learning updates toward the best next action (off-policy), so it learns the shortest route along the cliff edge even though exploration makes it fall sometimes. SARSA updates toward the action it actually takes next (on-policy), so it accounts for its own exploration and prefers a safer detour.
# pros: SARSA is safer during learning | Q-learning finds the optimum
# cons: Both tabular and slow to scale
# tags: SARSA, on-policy, off-policy, cliff
import numpy as np
import matplotlib.pyplot as plt

R, C = 4, 12
start, goal = (3, 0), (3, 11)
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def step(s, a):
    ns = (min(max(s[0] + moves[a][0], 0), R - 1), min(max(s[1] + moves[a][1], 0), C - 1))
    if ns[0] == 3 and 0 < ns[1] < 11:
        return start, -100.0, False  # fell off the cliff
    return ns, -1.0, ns == goal


def train(method, seed, episodes=500, alpha=0.5, gamma=1.0, eps=0.1):
    rng = np.random.default_rng(seed)
    Q = np.zeros((R, C, 4))
    rets = []
    pick = lambda s: rng.integers(4) if rng.random() < eps else Q[s].argmax()
    for _ in range(episodes):
        s, a, tot = start, pick(start), 0
        for _ in range(500):
            ns, r, done = step(s, a)
            na = pick(ns)
            tot += r
            target = r + gamma * (
                0 if done else (Q[ns].max() if method == "Q-learning" else Q[ns][na])
            )
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = ns, na
            if done:
                break
        rets.append(tot)
    return Q, np.array(rets)


res = {m: [train(m, s) for s in range(10)] for m in ("Q-learning", "SARSA")}
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
for m, c in zip(res, ["#ea4335", "#1a73e8"]):
    ax[0].plot(
        np.convolve(np.mean([r[1] for r in res[m]], 0), np.ones(10) / 10, "valid"),
        label=m,
        color=c,
        lw=2,
    )
    Q = res[m][0][0]
    s, path = start, [start]
    for _ in range(40):
        s, _, done = step(s, Q[s].argmax())
        path.append(s)
        if done:
            break
    ax[1].plot(
        [p[1] for p in path],
        [R - 1 - p[0] for p in path],
        "o-",
        color=c,
        label=f"{m} greedy path",
        lw=2,
        ms=4,
    )
    print(
        f"{m:11s} avg online return (last 100 eps): {np.mean([r[1][-100:].mean() for r in res[m]]):.1f}"
    )
ax[0].set(title="Online return per episode", xlabel="episode", ylim=(-120, 0))
ax[0].legend()
ax[1].add_patch(plt.Rectangle((0.5, -0.5), 10, 1, color="#202124", alpha=0.8))
ax[1].set(xlim=(-0.5, 11.5), ylim=(-0.5, 3.5), title="Greedy paths (black = cliff)")
ax[1].legend()
plt.show()
