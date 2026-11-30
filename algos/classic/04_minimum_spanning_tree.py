# title: Minimum Spanning Tree & Union-Find
# family: Graphs
# level: Intermediate
# summary: Connect every node with the cheapest set of edges: Kruskal and Prim on random points.
# idea: Kruskal sorts edges by weight and adds each one that does not create a cycle, detected with a Union-Find (disjoint-set) structure. Prim grows a single tree by always adding the cheapest edge leaving it. Both produce an MST of identical total weight.
# pros: Greedy and provably optimal | Network design, clustering
# cons: Undirected, connected graphs only
# complexity: O(E log E)
# tags: Kruskal, Prim, union-find, greedy
import heapq
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(2)
n = 40
P = rng.random((n, 2))
D = np.linalg.norm(P[:, None] - P[None], axis=-1)
edges = sorted((D[i, j], i, j) for i in range(n) for j in range(i + 1, n))
parent = list(range(n))
rank = [0] * n


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    a, b = find(a), find(b)
    if a == b:
        return False
    if rank[a] < rank[b]:
        a, b = b, a
    parent[b] = a
    rank[a] += rank[a] == rank[b]
    return True


kruskal, order = [], []
for w, i, j in edges:
    if union(i, j):
        kruskal.append((i, j))
        order.append(w)
    if len(kruskal) == n - 1:
        break
seen = {0}
pq = [(D[0, j], 0, j) for j in range(1, n)]
heapq.heapify(pq)
prim = []
while len(seen) < n:
    w, i, j = heapq.heappop(pq)
    if j in seen:
        continue
    seen.add(j)
    prim.append((i, j))
    for k in range(n):
        if k not in seen:
            heapq.heappush(pq, (D[j, k], j, k))
tot = lambda es: sum(D[i, j] for i, j in es)
print(
    f"Kruskal total {tot(kruskal):.4f} | Prim total {tot(prim):.4f} | identical weight: {abs(tot(kruskal) - tot(prim)) < 1e-9}"
)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, es, t in [(ax[0], kruskal, "Kruskal MST"), (ax[1], prim, "Prim MST")]:
    for i, j in es:
        a.plot(*P[[i, j]].T, color="#1a73e8", lw=1.8)
    a.scatter(*P.T, color="#ea4335", zorder=3, s=22)
    a.set(title=f"{t}  (weight {tot(es):.3f})", xticks=[], yticks=[])
ax[2].plot(np.cumsum(order), "o-", ms=3)
ax[2].set(title="Kruskal: total weight as edges are added", xlabel="edges added")
plt.show()
