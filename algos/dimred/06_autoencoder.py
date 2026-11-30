# title: Autoencoder from Scratch
# family: Neural
# level: Advanced
# summary: A neural network that learns to squeeze data through a bottleneck and rebuild it.
# idea: An encoder maps 64-pixel digits to a small code (here 2-D) and a decoder reconstructs the input. Training minimises reconstruction error with backpropagation. With non-linear activations it can beat PCA at the same code size.
# pros: Non-linear compression | Foundation for VAEs and denoisers
# cons: Needs training and tuning | Latent space is not guaranteed smooth
# tags: neural network, bottleneck, backprop, from scratch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data[:600] / 16.0
y = load_digits().target[:600]
rng = np.random.default_rng(0)
sizes = [64, 24, 2, 24, 64]
W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
B = [np.zeros(b) for b in sizes[1:]]
act = [np.tanh, lambda z: z, np.tanh, lambda z: 1 / (1 + np.exp(-z))]
dact = [lambda a: 1 - a**2, lambda a: 1, lambda a: 1 - a**2, lambda a: a * (1 - a)]
mW = [np.zeros_like(w) for w in W]
vW = [np.zeros_like(w) for w in W]
mB = [np.zeros_like(b) for b in B]
vB = [np.zeros_like(b) for b in B]


def forward(x):
    hs = [x]
    for w, b, f in zip(W, B, act):
        hs.append(f(hs[-1] @ w + b))
    return hs


losses, step = [], 0
for epoch in range(40):
    idx = rng.permutation(len(X))
    for s in range(0, len(X), 64):
        xb = X[idx[s : s + 64]]
        hs = forward(xb)
        step += 1
        d = (hs[-1] - xb) / len(xb) * dact[-1](hs[-1])
        for l in range(len(W) - 1, -1, -1):
            gW, gB = hs[l].T @ d, d.sum(0)
            if l:
                d = (d @ W[l].T) * dact[l - 1](hs[l])
            for p, g, m, v in ((W, gW, mW, vW), (B, gB, mB, vB)):
                m[l] = 0.9 * m[l] + 0.1 * g
                v[l] = 0.999 * v[l] + 0.001 * g * g
                p[l] -= 0.01 * (m[l] / (1 - 0.9**step)) / (np.sqrt(v[l] / (1 - 0.999**step)) + 1e-8)
    losses.append(((forward(X)[-1] - X) ** 2).mean())
hs = forward(X)
code = hs[2]  # output of the 2-unit bottleneck layer
p2 = PCA(2).fit(X)
pca_loss = ((p2.inverse_transform(p2.transform(X)) - X) ** 2).mean()
print(f"autoencoder MSE {losses[-1]:.4f}  vs PCA(2) MSE {pca_loss:.4f}")

fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
ax[0].plot(losses)
ax[0].axhline(pca_loss, color="#ea4335", ls="--", label="PCA(2)")
ax[0].legend()
ax[0].set(title="Reconstruction loss", xlabel="epoch")
sc = ax[1].scatter(*code.T, c=y, cmap="tab10", s=5)
ax[1].set_title("2-D code (latent space)")
for i in range(5):
    ax[2].imshow(X[i].reshape(8, 8), extent=(i * 9, i * 9 + 8, 9, 17), cmap="gray_r")
    ax[2].imshow(hs[-1][i].reshape(8, 8), extent=(i * 9, i * 9 + 8, 0, 8), cmap="gray_r")
ax[2].set(xlim=(0, 44), ylim=(0, 17), title="Original (top) vs reconstruction")
ax[2].axis("off")
g = np.linspace(code.min(0)[0], code.max(0)[0], 8), np.linspace(code.min(0)[1], code.max(0)[1], 8)
h = np.c_[np.repeat(g[0], 8), np.tile(g[1], 8)]
for w, b, f in zip(W[2:], B[2:], act[2:]):
    h = f(h @ w + b)
canvas = h.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
ax[3].imshow(canvas, cmap="gray_r")
ax[3].axis("off")
ax[3].set_title("Decoder sweeping the latent plane")
plt.show()
