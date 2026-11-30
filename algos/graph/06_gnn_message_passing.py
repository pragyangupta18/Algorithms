# title: Graph Neural Networks: Message Passing (GCN)
# family: Graph neural networks
# level: Advanced
# summary: Aggregate features from neighbouring nodes via message passing to classify vertices in a network.
# idea: Graph Convolutional Networks (GCN) generalize convolutions to non-Euclidean graph topologies. In each layer, every node computes a message from its neighbours: H^(l+1) = ReLU( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) ) where Ã = A + I (adjacency with self-loops) and D̃ is the diagonal degree matrix. Normalised aggregation prevents high-degree nodes from dominating the gradients.
# pros: Inductive capability on graph-structured data | Combines topological connectivity with node feature vectors
# cons: Over-smoothing when stacking many layers (all node representations converge) | Sensitive to graph noise
# complexity: O(|E|·d + |V|·d·d') per GCN layer
# tags: GCN, GNN, graph neural network, message passing, semi-supervised, Karate club
import numpy as np
import matplotlib.pyplot as plt

# Zachary's Karate Club benchmark graph (34 nodes, 2 factions)
# Faction 0 (Instructor, node 0) vs Faction 1 (President, node 33)
edges_raw = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
    (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
    (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
    (3, 7), (3, 12), (3, 13),
    (4, 6), (4, 10),
    (5, 6), (5, 10), (5, 16),
    (6, 16),
    (8, 30), (8, 32), (8, 33),
    (9, 33),
    (13, 33),
    (14, 32), (14, 33),
    (15, 32), (15, 33),
    (18, 32), (18, 33),
    (19, 33),
    (20, 32), (20, 33),
    (22, 32), (22, 33),
    (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
    (24, 25), (24, 27), (24, 31),
    (25, 31),
    (26, 29), (26, 33),
    (27, 33),
    (28, 31), (28, 33),
    (29, 32), (29, 33),
    (30, 32), (30, 33),
    (31, 32), (31, 33),
    (32, 33)
]
N = 34
A = np.zeros((N, N))
for u, v in edges_raw:
    A[u, v] = A[v, u] = 1.0

# Ground-truth labels: 0 = Mr. Hi's group, 1 = Officer's group
ground_truth = np.array([
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
])

# Semi-supervised setting: 4 labeled nodes (2 from each community)
train_mask = np.zeros(N, dtype=bool)
train_mask[[0, 1, 32, 33]] = True
test_mask = ~train_mask

# 1. Symmetric Normalised Adjacency: Â = D̃^(-1/2) Ã D̃^(-1/2)
A_tilde = A + np.eye(N)  # self-loops
d_tilde = A_tilde.sum(axis=1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(d_tilde))
A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt

# Initial node features: Degree & one-hot structural representations
X = np.eye(N)

# 2. 2-layer Graph Convolutional Network (GCN)
rng = np.random.default_rng(42)
hidden_dim = 4
out_dim = 2

W0 = rng.normal(0, 0.4, (N, hidden_dim))
W1 = rng.normal(0, 0.4, (hidden_dim, out_dim))


def forward(W0, W1):
    H1 = np.maximum(0, A_hat @ X @ W0)
    Z = A_hat @ H1 @ W1
    exp_Z = np.exp(Z - Z.max(axis=1, keepdims=True))
    probs = exp_Z / exp_Z.sum(axis=1, keepdims=True)
    return H1, Z, probs


# Training loop using semi-supervised Cross-Entropy
lr = 0.15
loss_hist = []
test_acc_hist = []

for epoch in range(1, 151):
    H1, Z, probs = forward(W0, W1)

    # Cross entropy loss on labeled seeds
    loss = -np.mean(np.log(probs[train_mask, ground_truth[train_mask]] + 1e-8))
    loss_hist.append(loss)

    # Backward pass
    dZ = np.zeros_like(probs)
    for idx in np.where(train_mask)[0]:
        dZ[idx] = probs[idx]
        dZ[idx, ground_truth[idx]] -= 1.0
    dZ /= train_mask.sum()

    # Gradients
    dW1 = (A_hat @ H1).T @ dZ
    dH1 = (dZ @ W1.T) * (H1 > 0)
    dW0 = (A_hat @ X).T @ (A_hat.T @ dH1)

    W1 -= lr * dW1
    W0 -= lr * dW0

    preds = np.argmax(probs, axis=1)
    acc = (preds[test_mask] == ground_truth[test_mask]).mean()
    test_acc_hist.append(acc)

H1, Z, final_probs = forward(W0, W1)
final_preds = np.argmax(final_probs, axis=1)
overall_acc = (final_preds == ground_truth).mean()
print(f"GCN Message Passing:")
print(f"  Loss: {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}")
print(f"  Test Accuracy on {test_mask.sum()} unseen nodes: {test_acc_hist[-1]*100:.1f}%")
print(f"  Overall Graph Accuracy: {overall_acc*100:.1f}%")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

pos = {}
phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
for i in range(N):
    if ground_truth[i] == 0:
        pos[i] = (-1.0 + 0.7 * np.cos(phi[i]), 0.7 * np.sin(phi[i]))
    else:
        pos[i] = (1.0 + 0.7 * np.cos(phi[i]), 0.7 * np.sin(phi[i]))
pos[0] = (-1.0, 0.0)
pos[33] = (1.0, 0.0)

for u, v in edges_raw:
    ax[0].plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#cccccc", lw=0.9, zorder=1)

node_colors = ["#1a73e8" if p == 0 else "#ea4335" for p in final_preds]
for i in range(N):
    size = 450 if train_mask[i] else 280
    ax[0].scatter(pos[i][0], pos[i][1], s=size, color=node_colors[i],
                  edgecolors="black", lw=2.5 if train_mask[i] else 1.0, zorder=2)
    ax[0].text(pos[i][0], pos[i][1], str(i), ha="center", va="center",
               fontsize=7, color="white", fontweight="bold")

ax[0].scatter([], [], s=450, color="#1a73e8", edgecolors="black", lw=2.5, label="Labeled Seed (Mr. Hi)")
ax[0].scatter([], [], s=450, color="#ea4335", edgecolors="black", lw=2.5, label="Labeled Seed (Officer)")
ax[0].set_title(f"GCN Node Classification (Test Accuracy: {test_acc_hist[-1]*100:.1f}%)")
ax[0].axis("off")
ax[0].legend(loc="lower center", ncol=2, framealpha=0.9, fontsize=8)

ax[1].plot(loss_hist, label="Cross-Entropy Loss (Seeds)", color="#d93025", lw=2)
ax[1].plot(np.array(test_acc_hist), label="Unseen Nodes Accuracy", color="#188038", lw=2)
ax[1].set_xlabel("Epoch")
ax[1].set_title("Message Passing Learning Curve")
ax[1].set_ylim(0, 1.05)
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
