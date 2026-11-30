# title: Self-Attention & Transformer Block
# family: Transformer
# level: Advanced
# summary: Every token looks at every other token and decides how much to listen to each.
# idea: Each token is projected into a query, key and value. Attention weights = softmax(Q·Kᵀ/√d); the output is the weighted sum of values. Multi-head attention runs several of these in parallel. A Transformer block adds residual connections, layer-norm and a feed-forward net. Positional encoding tells it word order.
# pros: Parallel over the sequence | Direct long-range links | Scales extremely well
# cons: O(n²) memory in sequence length | Needs lots of data
# complexity: O(n²·d)
# tags: attention, query key value, positional encoding
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
tokens = "the cat sat on the mat because it was tired".split()
n, d, heads = len(tokens), 16, 2
vocab = {w: rng.normal(0, 1, d) for w in set(tokens)}
pos = np.array(
    [
        [
            (
                np.sin(p / 10000 ** (2 * (i // 2) / d))
                if i % 2 == 0
                else np.cos(p / 10000 ** (2 * (i // 2) / d))
            )
            for i in range(d)
        ]
        for p in range(n)
    ]
)
X = np.array([vocab[w] for w in tokens]) + pos

softmax = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(
    -1, keepdims=True
)


def layer_norm(z):
    return (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-5)


dh = d // heads
Wq, Wk, Wv = [rng.normal(0, d**-0.5, (d, d)) for _ in range(3)]
Wo = rng.normal(0, d**-0.5, (d, d))
Q, K, V = (X @ W for W in (Wq, Wk, Wv))
attn = []
outs = []
for h in range(heads):
    s = slice(h * dh, (h + 1) * dh)
    A = softmax(Q[:, s] @ K[:, s].T / np.sqrt(dh))
    attn.append(A)
    outs.append(A @ V[:, s])
mha = np.concatenate(outs, -1) @ Wo
x1 = layer_norm(X + mha)  # residual + norm
ff = np.maximum(0, x1 @ rng.normal(0, 0.25, (d, 4 * d))) @ rng.normal(0, 0.12, (4 * d, d))
x2 = layer_norm(x1 + ff)
print(
    "block output shape:", x2.shape, "| attention rows sum to", attn[0].sum(1).round(2)[:3], "..."
)

fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for h in range(heads):
    ax[h].imshow(attn[h], cmap="Blues")
    ax[h].set(title=f"Head {h + 1} attention", xticks=range(n), yticks=range(n))
    ax[h].set_xticklabels(tokens, rotation=60)
    ax[h].set_yticklabels(tokens)
    ax[h].grid(False)
ax[2].imshow(pos.T, cmap="RdBu_r", aspect="auto")
ax[2].set(title="Positional encoding", xlabel="position", ylabel="dim")
ax[2].grid(False)
ax[3].imshow(x2.T, cmap="RdBu_r", aspect="auto")
ax[3].set(title="Block output", xlabel="token", ylabel="dim")
ax[3].grid(False)
plt.tight_layout()
plt.show()
