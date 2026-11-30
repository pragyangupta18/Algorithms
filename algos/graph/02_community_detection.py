# title: Community Detection: Louvain Modularity
# family: Graph clustering
# level: Intermediate
# summary: Discover hidden clusters, social circles, and functional modules in complex networks by maximising modularity.
# idea: Modularity Q measures the density of edges inside communities compared to a random graph null model: Q = (1/2m) ∑ [A_ij - k_i·k_j/(2m)] δ(c_i, c_j). The Louvain algorithm runs in two alternating phases: (1) locally move each node to the neighbouring community that yields the largest modularity gain ΔQ, and (2) aggregate nodes in the same community into super-nodes to build a coarse-grained graph. Repeat until modularity stabilizes.
# pros: Fast O(N log N) on sparse graphs | No need to specify number of clusters k upfront | Uncovers hierarchical community structure
# cons: Resolution limit can merge small communities in huge networks | Sensitive to tie-breaking order
# complexity: O(N log N) typical for sparse networks
# tags: community detection, modularity, Louvain, graph clustering, network science
import numpy as np
import matplotlib.pyplot as plt

# Generate a synthetic network with 3 distinct ground-truth communities + cross-links
rng = np.random.default_rng(42)
sizes = [8, 8, 8]
N = sum(sizes)
groups_true = np.repeat([0, 1, 2], sizes)

# Edge probabilities: high within group (0.65), low between groups (0.05)
A = np.zeros((N, N), dtype=int)
for i in range(N):
    for j in range(i + 1, N):
        p = 0.65 if groups_true[i] == groups_true[j] else 0.05
        if rng.random() < p:
            A[i, j] = A[j, i] = 1

# ensure graph connectivity
for i in range(1, N):
    if A[i].sum() == 0:
        target = rng.integers(0, i)
        A[i, target] = A[target, i] = 1

k = A.sum(axis=1)  # node degrees
m = A.sum() / 2    # total edges


def compute_modularity(communities):
    """Calculate Newman-Girvan modularity Q."""
    Q = 0.0
    for i in range(N):
        for j in range(N):
            if communities[i] == communities[j]:
                Q += A[i, j] - (k[i] * k[j]) / (2.0 * m)
    return Q / (2.0 * m)


# Louvain Phase 1: Local greedy node community reassignment
communities = np.arange(N)  # start: each node in its own community
q_history = [compute_modularity(communities)]

improved = True
pass_num = 0
while improved and pass_num < 15:
    improved = False
    pass_num += 1
    for i in rng.permutation(N):
        cur_c = communities[i]
        best_c = cur_c
        best_delta = 0.0

        # evaluate moving node i to neighbour communities
        nbr_comms = set(communities[np.where(A[i] > 0)[0]])
        for target_c in nbr_comms:
            if target_c == cur_c:
                continue
            # test temporary assignment
            communities[i] = target_c
            q_new = compute_modularity(communities)
            communities[i] = cur_c
            delta = q_new - q_history[-1]
            if delta > best_delta:
                best_delta = delta
                best_c = target_c

        if best_delta > 1e-5:
            communities[i] = best_c
            q_history.append(compute_modularity(communities))
            improved = True

# Remap community IDs to 0, 1, 2...
unique_c = sorted(set(communities))
comm_map = {old: new for new, old in enumerate(unique_c)}
communities = np.array([comm_map[c] for c in communities])

final_Q = compute_modularity(communities)
print(f"Louvain Community Detection finished in {pass_num} passes.")
print(f"Found {len(unique_c)} communities. Initial Q = {q_history[0]:.4f} -> Final Modularity Q = {final_Q:.4f}")
print("Community sizes:", [int((communities == c).sum()) for c in range(len(unique_c))])

# 2D spring layout visualization
# compute simple force-directed positions
pos = rng.normal(0, 1, (N, 2))
for _ in range(100):
    disp = np.zeros_like(pos)
    for i in range(N):
        for j in range(i + 1, N):
            diff = pos[i] - pos[j]
            dist = max(np.linalg.norm(diff), 0.01)
            unit = diff / dist
            # repulsion between all pairs
            rep = (1.0 / (dist ** 2)) * unit * 0.05
            disp[i] += rep
            disp[j] -= rep
            # attraction along edges
            if A[i, j] > 0:
                attr = (dist ** 2) * unit * 0.1
                disp[i] -= attr
                disp[j] += attr
    pos += np.clip(disp, -0.3, 0.3)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
cmap = plt.cm.get_cmap("tab10")

# Draw edges
for i in range(N):
    for j in range(i + 1, N):
        if A[i, j]:
            same = communities[i] == communities[j]
            ax[0].plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                       color="C0" if same else "#cccccc",
                       alpha=0.8 if same else 0.4,
                       lw=1.6 if same else 0.8, zorder=1)

# Draw nodes colored by community
for c in range(len(unique_c)):
    idx = np.where(communities == c)[0]
    ax[0].scatter(pos[idx, 0], pos[idx, 1], s=250, color=cmap(c),
                  edgecolors="black", lw=1.2, zorder=2, label=f"Community {c+1}")

for i in range(N):
    ax[0].text(pos[i, 0], pos[i, 1], str(i), ha="center", va="center",
               fontsize=8, fontweight="bold", color="white")

ax[0].set_title(f"Graph Partitioning (Modularity Q = {final_Q:.3f})")
ax[0].axis("off")
ax[0].legend(loc="upper right", framealpha=0.8)

# Modularity progression
ax[1].plot(q_history, "o-", color="#1a73e8", lw=2, ms=5)
ax[1].set_xlabel("Reassignment step")
ax[1].set_ylabel("Modularity Q")
ax[1].set_title("Modularity Optimization Curve")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
