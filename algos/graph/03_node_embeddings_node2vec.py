# title: Node Embeddings: Node2Vec & Random Walks
# family: Graph representation
# level: Advanced
# summary: Map network nodes into low-dimensional vector space preserving both local neighbourhoods and structural roles.
# idea: Node2Vec generates biased random walks controlled by two hyperparameters: p (return parameter: likelihood of revisiting the previous node, controls BFS-like local exploration) and q (in-out parameter: likelihood of moving to nodes farther away, controls DFS-like global exploration). The walks are treated as sentences fed into a Skip-Gram neural network with negative sampling, learning continuous embeddings where connected and structurally similar nodes cluster together.
# pros: Unsupervised representation learning | Flexible trade-off between homophily (community) and structural equivalence
# cons: Transductive: cannot embed newly added nodes without re-running | Quadratic transition precomputations on dense graphs
# complexity: O(|V| x walk_length x walks_per_node)
# tags: node2vec, DeepWalk, graph embeddings, random walk, Skip-Gram, GNN
import numpy as np
import matplotlib.pyplot as plt

# Generate a barbell graph: two dense cliques connected by a bridge
rng = np.random.default_rng(42)
clique1 = 6
bridge = 3
clique2 = 6
N = clique1 + bridge + clique2

adj = [[] for _ in range(N)]
# clique 1 (0 to 5)
for i in range(clique1):
    for j in range(i + 1, clique1):
        adj[i].append(j)
        adj[j].append(i)
# bridge (6, 7, 8)
adj[clique1 - 1].append(clique1)
adj[clique1].append(clique1 - 1)
for i in range(clique1, clique1 + bridge - 1):
    adj[i].append(i + 1)
    adj[i + 1].append(i)
adj[clique1 + bridge - 1].append(clique1 + bridge)
adj[clique1 + bridge].append(clique1 + bridge - 1)
# clique 2 (9 to 14)
c2_start = clique1 + bridge
for i in range(c2_start, N):
    for j in range(i + 1, N):
        adj[i].append(j)
        adj[j].append(i)

# 1. Biased 2nd-order Random Walk generator (Node2Vec)
p_param = 1.0  # return parameter
q_param = 0.5  # in-out parameter -> DFS exploration


def get_transition_prob(t, v):
    nbrs = adj[v]
    probs = []
    for x in nbrs:
        if x == t:
            probs.append(1.0 / p_param)
        elif x in adj[t]:
            probs.append(1.0)
        else:
            probs.append(1.0 / q_param)
    probs = np.array(probs)
    return probs / probs.sum()


def generate_walk(start_node, walk_len=10):
    walk = [start_node]
    if not adj[start_node]:
        return walk
    walk.append(rng.choice(adj[start_node]))
    while len(walk) < walk_len:
        cur = walk[-1]
        prev = walk[-2]
        nbrs = adj[cur]
        if not nbrs:
            break
        probs = get_transition_prob(prev, cur)
        walk.append(rng.choice(nbrs, p=probs))
    return walk


# Collect compact corpus of random walks
walks = []
for _ in range(12):
    for node in range(N):
        walks.append(generate_walk(node, walk_len=10))

# 2. Vectorized Skip-Gram with Negative Sampling
embed_dim = 8
W_target = rng.normal(0, 0.2, (N, embed_dim))
W_context = rng.normal(0, 0.2, (N, embed_dim))
lr = 0.08
window_size = 2
neg_samples = 3

loss_hist = []
# Precompute pairs for vectorised SGD
pairs = []
for walk in walks:
    for i, target in enumerate(walk):
        start = max(0, i - window_size)
        end = min(len(walk), i + window_size + 1)
        for j in range(start, end):
            if j != i:
                pairs.append((target, walk[j]))
pairs = np.array(pairs)

for epoch in range(25):
    epoch_loss = 0.0
    for target, ctx in pairs[rng.permutation(len(pairs))]:
        # Positive pair
        z_pos = np.dot(W_target[target], W_context[ctx])
        sig_pos = 1.0 / (1.0 + np.exp(-np.clip(z_pos, -10, 10)))
        epoch_loss += -np.log(sig_pos + 1e-8)
        grad_pos = sig_pos - 1.0

        # Negative pairs
        negs = rng.integers(0, N, size=neg_samples)
        z_neg = W_target[target] @ W_context[negs].T
        sig_neg = 1.0 / (1.0 + np.exp(-np.clip(z_neg, -10, 10)))
        epoch_loss += -np.sum(np.log(1.0 - sig_neg + 1e-8))

        # Gradient updates
        d_target = grad_pos * W_context[ctx] + (sig_neg[:, None] * W_context[negs]).sum(axis=0)
        W_context[ctx] -= lr * grad_pos * W_target[target]
        for n_idx, neg in enumerate(negs):
            W_context[neg] -= lr * sig_neg[n_idx] * W_target[target]
        W_target[target] -= lr * d_target

    loss_hist.append(epoch_loss / len(pairs))

print(f"Node2Vec: Loss {loss_hist[0]:.2f} -> {loss_hist[-1]:.2f}")

# Dimensionality reduction (PCA) of learned node embeddings to 2D
mean = W_target.mean(axis=0)
centered = W_target - mean
cov = centered.T @ centered
evals, evecs = np.linalg.eigh(cov)
proj2d = centered @ evecs[:, -2:]

sim_clique1 = (W_target[0] @ W_target[1]) / (np.linalg.norm(W_target[0]) * np.linalg.norm(W_target[1]))
sim_cross = (W_target[0] @ W_target[14]) / (np.linalg.norm(W_target[0]) * np.linalg.norm(W_target[14]))
print(f"Cosine similarity within Clique 1 (node 0 & 1): {sim_clique1:.3f}")
print(f"Cosine similarity across bridge (node 0 & 14): {sim_cross:.3f}")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

topo_pos = {}
for i in range(clique1):
    ang = 2 * np.pi * i / clique1
    topo_pos[i] = (-2.5 + 0.8 * np.cos(ang), 0.8 * np.sin(ang))
for idx, i in enumerate(range(clique1, clique1 + bridge)):
    topo_pos[i] = (-1.0 + 1.0 * idx, 0.0)
for idx, i in enumerate(range(c2_start, N)):
    ang = 2 * np.pi * idx / clique2
    topo_pos[i] = (2.5 + 0.8 * np.cos(ang), 0.8 * np.sin(ang))

for u in range(N):
    for v in adj[u]:
        if u < v:
            ax[0].plot([topo_pos[u][0], topo_pos[v][0]], [topo_pos[u][1], topo_pos[v][1]],
                       color="#aaaaaa", lw=1.2, zorder=1)

colors = ["#1a73e8"] * clique1 + ["#fbbc04"] * bridge + ["#34a853"] * clique2
for i in range(N):
    ax[0].scatter(topo_pos[i][0], topo_pos[i][1], s=350, color=colors[i], edgecolors="black", zorder=2)
    ax[0].text(topo_pos[i][0], topo_pos[i][1], str(i), ha="center", va="center", color="white", fontweight="bold")
ax[0].set_title("Barbell Graph (Clique 1 — Bridge — Clique 2)")
ax[0].axis("off")

for i in range(N):
    ax[1].scatter(proj2d[i, 0], proj2d[i, 1], s=350, color=colors[i], edgecolors="black", zorder=2)
    ax[1].text(proj2d[i, 0], proj2d[i, 1], str(i), ha="center", va="center", color="white", fontweight="bold")
ax[1].set_xlabel("PCA Component 1")
ax[1].set_ylabel("PCA Component 2")
ax[1].set_title("Learned Node2Vec Embeddings (2D Projection)")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
