# title: Multi-Layer Perceptron (Backpropagation)
# family: Feed-forward
# level: Intermediate
# summary: A neural network written in 40 lines of NumPy, learning a spiral no line can separate.
# idea: Each layer computes h = activation(W·x + b). The forward pass makes a prediction; the backward pass applies the chain rule layer by layer to get dLoss/dW, and gradient descent updates every weight. Hidden layers let the network bend its decision boundary.
# pros: Universal function approximator | Learns features automatically
# cons: Needs lots of data and tuning | Non-convex loss | Black box
# complexity: O(n · Σ layer sizes²) per epoch
# tags: backprop, chain rule, from scratch
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
N, K = 120, 3
X = np.zeros((N * K, 2))
y = np.zeros(N * K, int)
for k in range(K):
    r = np.linspace(0.05, 1, N)
    t = np.linspace(k * 4, (k + 1) * 4, N) + rng.normal(0, 0.2, N)
    X[k * N : (k + 1) * N] = np.c_[r * np.sin(t), r * np.cos(t)]
    y[k * N : (k + 1) * N] = k

sizes = [2, 32, 32, K]
W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
b = [np.zeros(s) for s in sizes[1:]]


def forward(x):
    a = [x]
    for i in range(len(W) - 1):
        a.append(np.maximum(0, a[-1] @ W[i] + b[i]))  # ReLU
    z = a[-1] @ W[-1] + b[-1]
    e = np.exp(z - z.max(1, keepdims=True))
    a.append(e / e.sum(1, keepdims=True))  # softmax
    return a


loss_hist, acc_hist, lr = [], [], 0.5
for epoch in range(1500):
    a = forward(X)
    loss_hist.append(-np.log(a[-1][range(len(y)), y] + 1e-9).mean())
    acc_hist.append((a[-1].argmax(1) == y).mean())
    d = a[-1].copy()
    d[range(len(y)), y] -= 1
    d /= len(y)  # dL/dz for softmax+CE
    for i in range(len(W) - 1, -1, -1):
        gW, gb = a[i].T @ d, d.sum(0)
        if i:
            d = (d @ W[i].T) * (a[i] > 0)  # back through ReLU
        W[i] -= lr * gW
        b[i] -= lr * gb
print(f"final loss {loss_hist[-1]:.3f}, accuracy {acc_hist[-1]:.3f}")

gx, gy = np.meshgrid(np.linspace(-1.2, 1.2, 250), np.linspace(-1.2, 1.2, 250))
Z = forward(np.c_[gx.ravel(), gy.ravel()])[-1].argmax(1).reshape(gx.shape)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].contourf(gx, gy, Z, cmap="Set2", alpha=0.6)
ax[0].scatter(*X.T, c=y, cmap="Set2", edgecolor="k", s=18)
ax[0].set_title("Learned decision regions")
ax[1].plot(loss_hist)
ax[1].set(title="Cross-entropy loss", xlabel="epoch")
ax[2].plot(acc_hist, color="#34a853")
ax[2].set(title="Accuracy", xlabel="epoch")
plt.show()
