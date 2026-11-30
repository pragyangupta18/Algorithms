# title: Q-Learning (Grid World)
# family: Value-based
# level: Intermediate
# summary: An agent learns to reach a goal and avoid traps purely from reward, with no map given.
# idea: Q(s,a) estimates the future reward of taking action a in state s. After every step it is nudged toward r + γ·max Q(s',·) (the Bellman target). With ε-greedy exploration the table converges to the optimal policy.
# pros: Model-free | Off-policy | Simple and proven to converge
# cons: Table size explodes with state space | Slow on large problems
# tags: Q-table, Bellman, temporal difference, epsilon-greedy
import numpy as np
import matplotlib.pyplot as plt

R, C = 5, 7
start, goal = (4, 0), (0, 6)
traps = {(1, 2), (2, 2), (3, 2), (1, 4), (2, 4), (3, 4)}
walls = {(2, 3), (3, 3)}
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up right down left


def step(s, a):
    ns = (s[0] + moves[a][0], s[1] + moves[a][1])
    if not (0 <= ns[0] < R and 0 <= ns[1] < C) or ns in walls:
        ns = s
    if ns == goal:
        return ns, 10.0, True
    if ns in traps:
        return ns, -10.0, True
    return ns, -0.1, False


rng = np.random.default_rng(0)
Q = np.zeros((R, C, 4))
rewards = []
alpha, gamma = 0.3, 0.95
for ep in range(1500):
    s, done, tot = start, False, 0
    eps = max(0.05, 1 - ep / 800)
    for _ in range(100):
        a = rng.integers(4) if rng.random() < eps else Q[s].argmax()
        ns, r, done = step(s, a)
        Q[s][a] += alpha * (r + gamma * (0 if done else Q[ns].max()) - Q[s][a])
        s = ns
        tot += r
        if done:
            break
    rewards.append(tot)
path, s = [start], start
for _ in range(30):
    s, _, done = step(s, Q[s].argmax())
    path.append(s)
    if done:
        break
print("greedy path length:", len(path) - 1, "| reached goal:", path[-1] == goal)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
V = Q.max(-1)
ax[0].imshow(V, cmap="RdYlGn")
ax[0].grid(False)
ax[0].set_title("State value  max Q(s,·) and policy")
for r in range(R):
    for c in range(C):
        if (r, c) in walls:
            ax[0].add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#202124"))
        elif (r, c) in traps:
            ax[0].text(c, r, "✗", ha="center", va="center", color="#c5221f", fontsize=14)
        elif (r, c) == goal:
            ax[0].text(c, r, "★", ha="center", va="center", fontsize=16)
        else:
            dy, dx = moves[Q[r, c].argmax()]
            ax[0].arrow(
                c - dx * 0.2, r - dy * 0.2, dx * 0.35, dy * 0.35, head_width=0.12, color="k"
            )
ax[0].plot([p[1] for p in path], [p[0] for p in path], "b-", lw=2, alpha=0.5)
k = 30
ax[1].plot(np.convolve(rewards, np.ones(k) / k, "valid"))
ax[1].set(title="Episode reward (moving avg)", xlabel="episode")
ax[2].imshow(Q.reshape(R * C, 4).T, aspect="auto", cmap="coolwarm")
ax[2].set(title="Q-table (rows: ↑ → ↓ ←)", xlabel="state")
ax[2].grid(False)
plt.show()
