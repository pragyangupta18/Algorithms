# title: Convolutional Neural Network (from scratch)
# family: CNN
# level: Advanced
# summary: Slide learnable filters over an image, pool, classify, with every gradient written by hand.
# idea: A convolution layer applies small filters across the image so the same pattern detector works anywhere. ReLU adds non-linearity, max-pooling shrinks the map and adds translation tolerance, and a dense layer classifies. Backprop through conv is itself a convolution.
# pros: Shares weights (few parameters) | Translation-aware | State of the art for images
# cons: Compute heavy | Needs data augmentation | Not rotation invariant
# complexity: O(n · filters · k² · H · W)
# tags: convolution, pooling, filters, digits
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

d = load_digits()
X = (d.images / 16.0)[:, None]
y = d.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
rng = np.random.default_rng(0)
F, k = 6, 3  # 6 filters of 3x3 -> 6x6 maps -> pool -> 3x3
Wc = rng.normal(0, 0.3, (F, 1, k, k))
bc = np.zeros(F)
Wd = rng.normal(0, 0.2, (F * 3 * 3, 10))
bd = np.zeros(10)


def patches(x):  # (n,1,8,8) -> (n,6,6,9)
    n = len(x)
    s = x.strides
    return np.lib.stride_tricks.as_strided(
        x[:, 0], (n, 6, 6, k, k), (s[0], s[2], s[3], s[2], s[3])
    ).reshape(n, 6, 6, 9)


def forward(x):
    P = patches(x)
    conv = P @ Wc.reshape(F, 9).T + bc  # (n,6,6,F)
    r = np.maximum(0, conv)
    pooled = r.reshape(len(x), 3, 2, 3, 2, F).max((2, 4))  # 2x2 max-pool -> (n,3,3,F)
    z = pooled.reshape(len(x), -1) @ Wd + bd
    e = np.exp(z - z.max(1, keepdims=True))
    return P, conv, r, pooled, e / e.sum(1, keepdims=True)


hist = []
lr = 0.3
for epoch in range(40):
    idx = rng.permutation(len(Xtr))
    for s in range(0, len(idx), 64):
        xb, yb = Xtr[idx[s : s + 64]], ytr[idx[s : s + 64]]
        n = len(xb)
        P, conv, r, pooled, p = forward(xb)
        dz = p.copy()
        dz[range(n), yb] -= 1
        dz /= n
        dpool = (dz @ Wd.T).reshape(n, 3, 3, F)
        mask = (
            r.reshape(n, 3, 2, 3, 2, F) == pooled[:, :, None, :, None, :]
        )  # route gradient to the max
        dr = (mask * dpool[:, :, None, :, None, :]).reshape(n, 6, 6, F) * (conv > 0)
        gWc = np.einsum("nijf,nijp->fp", dr, P).reshape(F, 1, k, k)
        gbc = dr.sum((0, 1, 2))
        Wd -= lr * pooled.reshape(n, -1).T @ dz
        bd -= lr * dz.sum(0)
        Wc -= lr * gWc
        bc -= lr * gbc
    hist.append(((forward(Xte)[-1].argmax(1) == yte).mean()))
print(f"test accuracy after training: {hist[-1]:.3f}")

p = forward(Xte)[-1].argmax(1)
fig = plt.figure(figsize=(14, 4.2))
a = fig.add_subplot(1, 4, 1)
a.plot(hist, color="#34a853")
a.set(title="Test accuracy", xlabel="epoch")
for i in range(F):
    a = fig.add_subplot(2, 12, 7 + i if i < 3 else 7 + i + 6)
    a.imshow(Wc[i, 0], cmap="RdBu")
    a.axis("off")
fig.text(0.4, 0.93, "Learned 3x3 filters", fontsize=11)
for i in range(6):
    a = fig.add_subplot(2, 12, 19 + i)
    a.imshow(Xte[i, 0], cmap="gray_r")
    a.axis("off")
    a.set_title(
        f"{p[i]}" + ("" if p[i] == yte[i] else "✗"),
        fontsize=9,
        color="#34a853" if p[i] == yte[i] else "#ea4335",
    )
plt.show()
