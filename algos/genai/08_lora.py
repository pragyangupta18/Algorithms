# title: LoRA: Low-Rank Fine-Tuning
# family: Fine-tuning
# level: Advanced
# summary: Adapt a frozen pretrained network to a new task by training only two small low-rank matrices.
# idea: Full fine-tuning updates every weight. LoRA freezes the pretrained matrix W and learns an update ΔW = A·B where A (d x r) and B (r x k) have a tiny rank r. Only r(d+k) numbers are trained instead of d·k, and the update can be merged back into W afterwards, so inference costs nothing extra. Here a network pretrained on one task is adapted to a rotated version of it, comparing full fine-tuning with LoRA at several ranks.
# pros: 10-1000x fewer trainable parameters | Small adapter files | No inference overhead after merging
# cons: Limited capacity at very low rank | Needs a good base model
# complexity: Trainable params: r(d+k) instead of d*k
# tags: LoRA, PEFT, fine-tuning, low-rank, adapters
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

rng = np.random.default_rng(0)
d, h = 24, 32


def make_task(seed):
    X, y = make_classification(800, d, n_informative=8, n_redundant=0, n_classes=2, class_sep=1.4, random_state=seed)
    return X, y


Xa, ya = make_task(1)
# new task: same features, but the useful directions are rotated -> pretrained weights are partly wrong
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
mix = 0.5 * np.eye(d) + 0.5 * Q
Xb0, yb_all = make_task(2)
Xb_all = Xb0 @ mix
Xb, yb = Xb_all[:150], yb_all[:150]  # tiny fine-tuning set
Xt, yt = Xb_all[600:], yb_all[600:]


def sig(z):
    return 1 / (1 + np.exp(-z))


def train(Xs, ys, W1, w2, steps, lr, A=None, B=None, train_base=True):
    """Two-layer net. W1 can have a low-rank adapter W1 + A@B (A: d x r, B: r x h)."""
    for _ in range(steps):
        Weff = W1 + (A @ B if A is not None else 0)
        z = Xs @ Weff
        a = np.maximum(z, 0)
        p = sig(a @ w2)
        err = (p - ys) / len(ys)
        gw2 = a.T @ err
        gz = np.outer(err, w2) * (z > 0)
        gW = Xs.T @ gz
        if train_base:
            W1 -= lr * gW
        w2 -= lr * gw2
        if A is not None:
            gA, gB = gW @ B.T, A.T @ gW
            A -= lr * gA
            B -= lr * gB
    return W1, w2, A, B


def acc(X, y, W1, w2, A=None, B=None):
    Weff = W1 + (A @ B if A is not None else 0)
    return float(((sig(np.maximum(X @ Weff, 0) @ w2) > 0.5) == y).mean())


# 1. pretrain on task A
W1 = rng.normal(0, 0.15, (d, h))
w2 = rng.normal(0, 0.15, h)
W1, w2, _, _ = train(Xa, ya, W1, w2, 300, 0.5)
print(f"pretrained: accuracy on task A = {acc(Xa, ya, W1, w2):.3f}, on new task B = {acc(Xt, yt, W1, w2):.3f}")

# 2. adapt to task B
res = {}
base = acc(Xt, yt, W1, w2)
W1f, w2f, _, _ = train(Xb, yb, W1.copy(), w2.copy(), 200, 0.3)
res["full fine-tune"] = (d * h + h, acc(Xt, yt, W1f, w2f))
for r in [1, 2, 4, 8]:
    A = rng.normal(0, 0.05, (d, r))
    B = np.zeros((r, h))  # B starts at zero so the adapter begins as an exact no-op
    A_, B_ = A.copy(), B.copy()
    _, w2l, A_, B_ = train(Xb, yb, W1.copy(), w2.copy(), 200, 0.3, A_, B_, train_base=False)
    res[f"LoRA r={r}"] = (r * (d + h) + h, acc(Xt, yt, W1, w2l, A_, B_))
print(f"{'method':16s} {'trainable params':>17s} {'test acc on B':>14s}")
print(f"{'frozen (no tune)':16s} {0:17d} {base:14.3f}")
for k, (n, a_) in res.items():
    print(f"{k:16s} {n:17d} {a_:14.3f}")

names = ["frozen"] + list(res)
accs = [base] + [v[1] for v in res.values()]
params = [0] + [v[0] for v in res.values()]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].bar(names, accs, color=["C7", "C3"] + ["C0"] * len(res))
ax[0].set(title="Accuracy on the new task", ylim=(0.4, 1.0), ylabel="accuracy")
ax[0].tick_params(axis="x", rotation=40)
ax[1].scatter(params[1:], accs[1:], s=70, c=["C3"] + ["C0"] * (len(res) - 1))
for n_, p_, a_ in zip(names[1:], params[1:], accs[1:]):
    ax[1].annotate(n_, (p_, a_), textcoords="offset points", xytext=(6, -3), fontsize=8)
ax[1].set(title="Accuracy vs trainable parameters", xlabel="trainable parameters", ylabel="accuracy", xscale="log")
plt.show()
