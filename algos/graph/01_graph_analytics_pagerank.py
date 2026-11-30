# title: Graph Analytics: PageRank & Centralities
# family: Graph algorithms
# level: Beginner
# summary: Rank web pages and discover key influencer nodes in a network with random-surfer dynamics.
# idea: PageRank models a web surfer who follows random links with probability d (damping factor) and teleports to a random page with probability 1-d: r = d·M·r + (1-d)/N. Degree centrality counts immediate connections, closeness measures shortest-path distance to all others, and betweenness counts how often a node sits on shortest paths between other pairs.
# pros: Scalable to billions of nodes | Power iteration converges geometrically | Resistant to simple spam
# cons: Dead ends (dangling nodes) require teleportation | Ignores link context and text content
# complexity: O(E x iterations) for power iteration
# tags: PageRank, graph, centrality, network, random walk, HITS
import numpy as np
import matplotlib.pyplot as plt

# build a directed graph (10 nodes representing web pages or social influencers)
nodes = ["Google", "Stanford", "MIT", "Wikipedia", "Blog A", "Blog B", "News", "Gov Portal", "Forum", "Paper"]
N = len(nodes)
edges = [
    (0, 1), (0, 2), (0, 3), (0, 6),
    (1, 0), (1, 2), (1, 9),
    (2, 0), (2, 1), (2, 9),
    (3, 0), (3, 6), (3, 7), (3, 8),
    (4, 0), (4, 3), (4, 5),
    (5, 3), (5, 6),
    (6, 0), (6, 3), (6, 7),
    (7, 3), (7, 6),
    (8, 3), (8, 6), (8, 4),
    (9, 1), (9, 2),
]

# adjacency matrix and column-stochastic transition matrix
A = np.zeros((N, N))
for u, v in edges:
    A[u, v] = 1.0

# out-degrees
out_deg = A.sum(axis=1)
M = np.zeros((N, N))
for i in range(N):
    if out_deg[i] > 0:
        M[:, i] = A[i, :] / out_deg[i]
    else:
        M[:, i] = 1.0 / N  # dangling node handling

# 1. Power Iteration PageRank
d = 0.85
r = np.ones(N) / N
history = [r.copy()]
for step in range(30):
    r_next = d * (M @ r) + (1.0 - d) / N
    history.append(r_next.copy())
    if np.linalg.norm(r_next - r, 1) < 1e-8:
        break
    r = r_next

history = np.array(history)
print(f"PageRank converged in {len(history)} iterations.")
rank_order = np.argsort(-r)
print("Top nodes by PageRank:")
for rank, idx in enumerate(rank_order[:5], 1):
    print(f"  #{rank}: {nodes[idx]:12s} score = {r[idx]:.4f} (in-degree = {int(A[:, idx].sum())})")

# 2. Degree, Closeness, and Shortest-Path Betweenness Centrality
in_deg = A.sum(axis=0)
dist = np.full((N, N), np.inf)
np.fill_diagonal(dist, 0)
for u, v in edges:
    dist[u, v] = 1
for k in range(N):  # Floyd-Warshall for all-pairs shortest paths
    dist = np.minimum(dist, dist[:, k, None] + dist[None, k, :])

closeness = np.zeros(N)
for i in range(N):
    reachable = dist[i, dist[i] < np.inf]
    closeness[i] = (len(reachable) - 1) / (reachable.sum() + 1e-8) if len(reachable) > 1 else 0

# Betweenness: fraction of shortest paths passing through each vertex
betweenness = np.zeros(N)
for s in range(N):
    for t in range(N):
        if s != t and dist[s, t] < np.inf:
            d_st = dist[s, t]
            for v in range(N):
                if v != s and v != t:
                    if dist[s, v] + dist[v, t] == d_st:
                        betweenness[v] += 1.0 / (N - 1) / (N - 2)

# Visualize graph with node sizes proportional to PageRank
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
np.random.seed(42)
pos = {
    0: (0.0, 0.0), 1: (-1.2, 0.8), 2: (-1.0, -0.9), 3: (1.2, 0.2),
    4: (2.0, 1.2), 5: (2.2, -0.4), 6: (0.8, -1.3), 7: (1.8, -1.2),
    8: (1.5, 1.8), 9: (-2.0, 0.0)
}

for u, v in edges:
    p1, p2 = pos[u], pos[v]
    ax[0].annotate("", xy=p2, xytext=p1,
                   arrowprops=dict(arrowstyle="-|>", color="gray", lw=1.2, alpha=0.6,
                                   shrinkA=14, shrinkB=14, mutation_scale=12))

sizes = 600 + 4000 * (r / r.max())
colors = r
scatter = ax[0].scatter([pos[i][0] for i in range(N)], [pos[i][1] for i in range(N)],
                        s=sizes, c=colors, cmap="viridis", zorder=3, edgecolors="black", lw=1.5)
for i in range(N):
    ax[0].text(pos[i][0], pos[i][1], nodes[i], ha="center", va="center",
               fontsize=8, fontweight="bold", color="white" if colors[i] < 0.1 else "black")
ax[0].set_title("Network Graph (Node size & color = PageRank)")
ax[0].axis("off")

# Convergence & comparison plot
ax[1].plot(history, alpha=0.7)
ax[1].set_xlabel("Iteration")
ax[1].set_ylabel("PageRank score")
ax[1].set_title("Power Iteration Convergence")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
