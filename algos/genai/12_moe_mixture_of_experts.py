# title: Mixture of Experts (MoE) & Sparse Routing
# family: LLM architecture
# level: Advanced
# summary: Scale model capacity to hundreds of billions of parameters while keeping inference compute cheap with sparse routing.
# idea: Instead of a single dense feedforward network (FFN), a Mixture of Experts (MoE) layer contains E independent expert networks. A gating router computes routing logits H(x) = x·W_gate and selects the Top-k experts (e.g. Top-2 out of 8 experts in Mixtral). The output is the weighted sum: y = ∑ Softmax(Top-k(H(x)))_i · Expert_i(x). An auxiliary load-balancing loss prevents the router from collapsing onto just 1 or 2 popular experts.
# pros: Massive parameter capacity with fast inference speed (activates only k/E parameters) | Specialised sub-networks
# cons: Higher VRAM footprint (all experts must reside in memory) | Routing instability and load balancing overhead
# complexity: Compute: O(k x d x d_ff) instead of O(E x d x d_ff)
# tags: MoE, Mixture of Experts, Mixtral, sparse routing, load balancing, Transformer
import numpy as np
import matplotlib.pyplot as plt

# Simulate an MoE layer: input dim D, E=4 experts, Top-k=2 active per token
rng = np.random.default_rng(42)
B = 16       # batch of tokens
D = 8        # embedding dim
H = 16       # expert hidden dimension
E = 4        # total number of experts
top_k = 2    # active experts per token

# Generate diverse input tokens from 3 clusters (e.g. math tokens, code tokens, literature tokens)
centers = np.array([[2, 0, 0, 0, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0, 0, 0]])
X = np.vstack([rng.normal(c, 0.3, (B // len(centers), D)) for c in centers])
X = X / np.linalg.norm(X, axis=1, keepdims=True)

# MoE Layer Parameters
W_gate = rng.normal(0, 0.4, (D, E))  # Router gating weights
# E expert networks: W1: (D, H), W2: (H, D)
expert_W1 = [rng.normal(0, 0.3, (D, H)) for _ in range(E)]
expert_W2 = [rng.normal(0, 0.3, (H, D)) for _ in range(E)]


def moe_forward(x_batch):
    """Forward pass with Top-k Sparse Gating."""
    # 1. Router logits and Softmax
    gate_logits = x_batch @ W_gate  # (B, E)
    gate_exp = np.exp(gate_logits - np.max(gate_logits, axis=-1, keepdims=True))
    gate_probs = gate_exp / np.sum(gate_exp, axis=-1, keepdims=True)

    # 2. Top-k gating selection
    topk_indices = np.argsort(-gate_logits, axis=-1)[:, :top_k]  # (B, top_k)

    # Extract Top-k weights and re-normalize them
    topk_weights = np.take_along_axis(gate_probs, topk_indices, axis=-1)
    topk_weights /= np.sum(topk_weights, axis=-1, keepdims=True)

    # 3. Route tokens through selected experts
    out = np.zeros_like(x_batch)
    expert_usage = np.zeros(E, dtype=int)

    for b in range(len(x_batch)):
        x_tok = x_batch[b]
        for slot in range(top_k):
            exp_id = topk_indices[b, slot]
            weight = topk_weights[b, slot]
            expert_usage[exp_id] += 1

            # Expert forward pass: ReLU(x @ W1) @ W2
            hidden = np.maximum(0, x_tok @ expert_W1[exp_id])
            exp_out = hidden @ expert_W2[exp_id]
            out[b] += weight * exp_out

    # 4. Load Balancing Loss: L_aux = E * ∑ (f_i * P_i)
    # f_i = fraction of tokens routed to expert i, P_i = average routing probability for expert i
    f_i = expert_usage / (len(x_batch) * top_k)
    P_i = np.mean(gate_probs, axis=0)
    aux_loss = E * np.sum(f_i * P_i)

    return out, gate_probs, topk_indices, expert_usage, aux_loss


output, probs, assignments, usage, aux_loss = moe_forward(X)

print(f"MoE Layer Configuration:")
print(f"  Input Tokens: {len(X)}, Dim: {D}, Total Experts: {E}, Active Experts per Token: {top_k}")
print(f"  Expert Load Usage (tokens dispatched): {usage.tolist()}")
print(f"  Auxiliary Load-Balancing Loss: {aux_loss:.4f} (Ideal balanced = 1.0)")
print(f"  Compute savings: {top_k}/{E} = {top_k/E*100:.0f}% of FFN parameters evaluated per token!")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Routing Probability Heatmap: Tokens vs Experts
im = ax[0].imshow(probs, aspect="auto", cmap="Blues")
for b in range(len(X)):
    for exp_id in assignments[b]:
        ax[0].plot(exp_id, b, "r*", markersize=8)
ax[0].set_xlabel("Expert Index (0..3)")
ax[0].set_ylabel("Token Index in Batch")
ax[0].set_title(f"Sparse Router Gating Probabilities (Red star = Selected Top-{top_k})")
plt.colorbar(im, ax=ax[0])

# Expert utilization bar chart
ax[1].bar([f"Expert {e+1}" for e in range(E)], usage, color=["#1a73e8", "#ea4335", "#fbbc04", "#34a853"], width=0.5)
ax[1].axhline(len(X) * top_k / E, color="black", linestyle="--", label="Target Balanced Load")
ax[1].set_ylabel("Tokens Routed")
ax[1].set_title("Expert Token Dispatch & Load Balance")
ax[1].legend()
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
