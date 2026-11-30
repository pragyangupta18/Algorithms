# title: Graph Search: BFS, DFS, Dijkstra & A*
# family: Graphs
# level: Intermediate
# summary: Four ways to find a path through a maze, and how many cells each one explores.
# idea: BFS explores in rings and finds the shortest path in unweighted graphs. DFS dives deep and may find a long path. Dijkstra expands the cheapest frontier node first (handles weights). A* adds a heuristic (distance to goal) so it explores far fewer nodes while staying optimal when the heuristic is admissible.
# pros: Core of routing, games, planning
# cons: Memory can be large | A* needs a good heuristic
# complexity: BFS/DFS O(V+E) · Dijkstra O((V+E) log V)
# tags: BFS, DFS, Dijkstra, A-star, maze
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(5)
H, W = 31, 31
grid = np.ones((H, W), int)


def carve(r, c):
    grid[r, c] = 0
    d = [(0, 2), (2, 0), (0, -2), (-2, 0)]
    rng.shuffle(d)
    for dr, dc in d:
        nr, nc = r + dr, c + dc
        if 0 < nr < H - 1 and 0 < nc < W - 1 and grid[nr, nc]:
            grid[r + dr // 2, c + dc // 2] = 0
            carve(nr, nc)


carve(1, 1)
for _ in range(220):
    grid[rng.integers(1, H - 1), rng.integers(1, W - 1)] = (
        0  # knock out walls so several routes exist
    )
S, G = (1, 1), (H - 2, W - 2)
grid[G] = 0
nbrs = lambda p: [
    (p[0] + a, p[1] + b)
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
    if grid[p[0] + a, p[1] + b] == 0
]


def rebuild(prev):
    p, path = G, []
    while p in prev:
        path.append(p)
        p = prev[p]
    return path + [S]


def bfs():
    q, prev, seen = deque([S]), {}, {S}
    while q:
        u = q.popleft()
        if u == G:
            break
        for v in nbrs(u):
            if v not in seen:
                seen.add(v)
                prev[v] = u
                q.append(v)
    return rebuild(prev), seen


def dfs():
    st, prev, seen = [S], {}, set()
    while st:
        u = st.pop()
        if u in seen:
            continue
        seen.add(u)
        if u == G:
            break
        for v in nbrs(u):
            if v not in seen:
                prev[v] = u
                st.append(v)
    return rebuild(prev), seen


def best_first(h):
    pq, dist, prev, seen = [(h(S), 0, S)], {S: 0}, {}, set()
    while pq:
        _, d, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        if u == G:
            break
        for v in nbrs(u):
            if d + 1 < dist.get(v, 1e9):
                dist[v] = d + 1
                prev[v] = u
                heapq.heappush(pq, (d + 1 + h(v), d + 1, v))
    return rebuild(prev), seen


manh = lambda p: abs(p[0] - G[0]) + abs(p[1] - G[1])
res = {"BFS": bfs(), "DFS": dfs(), "Dijkstra": best_first(lambda p: 0), "A*": best_first(manh)}
fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
for a, (n, (path, seen)) in zip(ax, res.items()):
    img = np.where(grid == 1, 0.0, 1.0)
    show = np.dstack([img, img, img])
    for r, c in seen:
        show[r, c] = [0.72, 0.84, 0.98]
    for r, c in path:
        show[r, c] = [0.92, 0.26, 0.21]
    a.imshow(show)
    a.set(xticks=[], yticks=[], title=f"{n}: path {len(path) - 1}, explored {len(seen)}")
    a.grid(False)
    print(f"{n:9s} path length {len(path) - 1:3d}   cells explored {len(seen):4d}")
plt.show()
