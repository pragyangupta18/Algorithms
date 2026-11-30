# title: Tiny GPT (trained from scratch)
# family: Transformer LM
# level: Advanced
# summary: A real next-character Transformer with causal attention, trained in pure NumPy, that learns to write text.
# idea: GPT is a stack of blocks that predict the next token. Each position builds a query, key and value; a causal mask stops it looking at the future; softmax(QKᵀ/√d) mixes the values. A residual connection and an MLP follow, then a linear layer scores every vocabulary item. Training minimises cross-entropy of the true next character. Here one attention head and an MLP are enough to learn the grammar of a small corpus; GPT-4 is the same recipe with billions more parameters.
# pros: Exactly the architecture behind ChatGPT | Attention map is inspectable
# cons: Tiny model, tiny corpus | Manual backprop is long | Real LLMs need GPUs
# complexity: O(T^2 d) per layer per sequence
# tags: GPT, transformer, causal attention, language model, backprop
import numpy as np
import matplotlib.pyplot as plt

text = (
    "the cat sat on the mat. the dog sat on the rug. the cat saw the dog. "
    "the dog saw the cat. a cat and a dog sat on a mat. the dog ate the bone. "
    "the cat ate the fish. "
) * 4
chars = sorted(set(text))
V = len(chars)
ci = {c: i for i, c in enumerate(chars)}
data = np.array([ci[c] for c in text])
T, D, H, B = 24, 32, 64, 32
rng = np.random.default_rng(0)
g = lambda *s, sc=0.08: rng.normal(0, sc, s)
P = {
    "E": g(V, D),
    "Pos": g(T, D),
    "Wq": g(D, D),
    "Wk": g(D, D),
    "Wv": g(D, D),
    "Wp": g(D, D),
    "W1": g(D, H),
    "W2": g(H, D),
    "Wo": g(D, V),
}
mask = np.triu(np.ones((T, T), bool), 1)


def forward(tok):
    Bn, Tn = tok.shape
    x = P["E"][tok] + P["Pos"][:Tn]
    q, k, v = x @ P["Wq"], x @ P["Wk"], x @ P["Wv"]
    s = q @ k.transpose(0, 2, 1) / np.sqrt(D)
    s = np.where(mask[:Tn, :Tn], -1e9, s)
    A = np.exp(s - s.max(-1, keepdims=True))
    A /= A.sum(-1, keepdims=True)
    a = A @ v
    h = x + a @ P["Wp"]
    z = h @ P["W1"]
    r = np.maximum(z, 0)
    h2 = h + r @ P["W2"]
    logits = h2 @ P["Wo"]
    return logits, (tok, x, q, k, v, A, a, h, z, r, h2)


def softmax(l):
    e = np.exp(l - l.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def loss_and_grads(tok, tgt):
    logits, (tok, x, q, k, v, A, a, h, z, r, h2) = forward(tok)
    p = softmax(logits)
    Bn, Tn = tok.shape
    loss = -np.log(p[np.arange(Bn)[:, None], np.arange(Tn), tgt]).mean()
    dl = p.copy()
    dl[np.arange(Bn)[:, None], np.arange(Tn), tgt] -= 1
    dl /= Bn * Tn
    G = {}
    f = lambda m: m.reshape(-1, m.shape[-1])
    G["Wo"] = f(h2).T @ f(dl)
    dh2 = dl @ P["Wo"].T
    G["W2"] = f(r).T @ f(dh2)
    dz = (dh2 @ P["W2"].T) * (z > 0)
    G["W1"] = f(h).T @ f(dz)
    dh = dh2 + dz @ P["W1"].T
    G["Wp"] = f(a).T @ f(dh)
    da = dh @ P["Wp"].T
    dA = da @ v.transpose(0, 2, 1)
    dv = A.transpose(0, 2, 1) @ da
    ds = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(D)
    dq, dk = ds @ k, ds.transpose(0, 2, 1) @ q
    G["Wq"], G["Wk"], G["Wv"] = f(x).T @ f(dq), f(x).T @ f(dk), f(x).T @ f(dv)
    dx = dh + dq @ P["Wq"].T + dk @ P["Wk"].T + dv @ P["Wv"].T
    G["Pos"] = np.zeros_like(P["Pos"])
    G["Pos"][:Tn] = dx.sum(0)
    G["E"] = np.zeros_like(P["E"])
    np.add.at(G["E"], tok, dx)
    return loss, G


m = {k: np.zeros_like(v) for k, v in P.items()}
vv = {k: np.zeros_like(v) for k, v in P.items()}
hist = []
for step in range(1, 701):
    ix = rng.integers(0, len(data) - T - 1, B)
    tok = np.stack([data[i : i + T] for i in ix])
    tgt = np.stack([data[i + 1 : i + T + 1] for i in ix])
    loss, G = loss_and_grads(tok, tgt)
    lr = 3e-3 * (0.2 + 0.8 * min(1, step / 50))
    for k_ in P:  # Adam
        m[k_] = 0.9 * m[k_] + 0.1 * G[k_]
        vv[k_] = 0.999 * vv[k_] + 0.001 * G[k_] ** 2
        P[k_] -= lr * (m[k_] / (1 - 0.9**step)) / (np.sqrt(vv[k_] / (1 - 0.999**step)) + 1e-8)
    hist.append(loss)
    if step in (1, 100, 300, 700):
        print(f"step {step:3d}  loss {loss:.3f}  (random guess = {np.log(V):.3f})")


def generate(prompt, n=110, temp=0.7):
    seq = [ci[c] for c in prompt]
    for _ in range(n):
        ctx = np.array(seq[-T:])[None]
        lg = forward(ctx)[0][0, -1] / temp
        seq.append(rng.choice(V, p=softmax(lg)))
    return "".join(chars[i] for i in seq)


print("\nprompt 'the cat' ->")
print(generate("the cat"))
print("prompt 'a dog' ->")
print(generate("a dog"))

sample = "the cat sat on the mat"
ids = np.array([[ci[c] for c in sample]])
_, cache = forward(ids)
Att = cache[5][0]

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(hist, alpha=0.4)
ax[0].plot(np.convolve(hist, np.ones(20) / 20, "valid"), "C3")
ax[0].axhline(np.log(V), color="k", ls="--", lw=1)
ax[0].set(title="Training loss (dashed = random guessing)", xlabel="step", ylabel="cross-entropy")
n = len(sample)
ax[1].imshow(Att, cmap="Blues")
ax[1].set(title="Causal attention: row = current char, column = char attended", xticks=range(n), yticks=range(n))
ax[1].set_xticklabels(list(sample), fontsize=8)
ax[1].set_yticklabels(list(sample), fontsize=8)
ax[1].grid(False)
plt.show()
