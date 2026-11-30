# title: Planning with A*: the 8-Puzzle
# family: Planning & heuristic search
# level: Intermediate
# summary: Find the shortest sequence of moves with A*, and see how a better heuristic searches far fewer states.
# idea: Planning means finding actions that turn a start state into a goal. A* expands states in order of f = g + h, where g is the cost so far and h estimates the cost remaining. If h never overestimates (admissible), A* returns an optimal plan. A more informed heuristic (Manhattan distance beats misplaced tiles) prunes more of the search space without losing optimality.
# pros: Optimal when h is admissible | Heuristics cut search dramatically
# cons: Memory grows with explored states | Needs a good heuristic
# complexity: O(b^d) worst case; much less with a strong heuristic
# tags: A*, heuristic, admissible, planning, 8-puzzle, BFS
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def moves(s):
    z = s.index(0)
    r, c = divmod(z, 3)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            n = nr * 3 + nc
            t = list(s)
            t[z], t[n] = t[n], t[z]
            yield tuple(t)


def h_zero(s):
    return 0


def h_misplaced(s):
    return sum(1 for i, v in enumerate(s) if v and v != GOAL[i])


def h_manhattan(s):
    return sum(abs(i // 3 - (v - 1) // 3) + abs(i % 3 - (v - 1) % 3) for i, v in enumerate(s) if v)


def astar(start, h):
    pq = [(h(start), 0, start)]
    best, parent, expanded = {start: 0}, {start: None}, 0
    while pq:
        f, g, s = heapq.heappop(pq)
        if g > best[s]:
            continue
        expanded += 1
        if s == GOAL:
            path = []
            while s:
                path.append(s)
                s = parent[s]
            return path[::-1], expanded
        for n in moves(s):
            if g + 1 < best.get(n, 1e9):
                best[n] = g + 1
                parent[n] = s
                heapq.heappush(pq, (g + 1 + h(n), g + 1, n))


def random_start(k, seed):
    rng = np.random.default_rng(seed)
    s = GOAL
    for _ in range(k):
        s = list(moves(s))[rng.integers(len(list(moves(s))))]
    return s


starts = [random_start(60, sd) for sd in range(8)]
rows = []
for s in starts:
    row = {}
    for name, h in (("BFS-like (h=0)", h_zero), ("misplaced tiles", h_misplaced), ("Manhattan", h_manhattan)):
        path, exp = astar(s, h)
        row[name] = exp
        row["len"] = len(path) - 1
    rows.append(row)
names = ["BFS-like (h=0)", "misplaced tiles", "Manhattan"]
mean = {n: np.mean([r[n] for r in rows]) for n in names}
print("optimal plan lengths:", [r["len"] for r in rows])
for n in names:
    print(f"{n:16s} expanded on average: {mean[n]:8.0f} states")
print(f"Manhattan expands {mean[names[0]]/mean[names[2]]:.0f}x fewer states than uninformed search")

path, _ = astar(starts[3], h_manhattan)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
ax[0].bar(range(3), [mean[n] for n in names], color=["C7", "C1", "C2"])
ax[0].set_xticks(range(3))
ax[0].set_xticklabels(names)
ax[0].set(title="States expanded (average of 8 puzzles)", yscale="log")
ax[1].axis("off")
show = [0, len(path) // 3, 2 * len(path) // 3, len(path) - 1]
for k, idx in enumerate(show):
    sub = fig.add_axes([0.5 + k * 0.125, 0.25, 0.11, 0.5])
    sub.imshow(np.array(path[idx]).reshape(3, 3) == 0, cmap="Greys", alpha=0.25)
    for i, v in enumerate(path[idx]):
        if v:
            sub.text(i % 3, i // 3, v, ha="center", va="center", fontsize=15)
    sub.set(xticks=[], yticks=[], title=f"move {idx}")
    sub.grid(False)
ax[1].set_title(f"Optimal plan: {len(path)-1} moves", y=1.05)
plt.show()
