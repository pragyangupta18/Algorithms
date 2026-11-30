# title: Perceptron from Scratch
# family: Linear models
# level: Beginner
# summary: The 1958 ancestor of neural networks, watch it learn a line mistake by mistake.
# idea: For every misclassified point the perceptron nudges the weights toward it: w ← w + lr·y·x. If the data is linearly separable it is guaranteed to converge.
# pros: Tiny and fast | Online learning | Foundation of neural nets
# cons: Fails on non-separable data (XOR) | No probabilities
# complexity: O(n·d) per epoch
# tags: neuron, online learning, from scratch
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(5)
X = np.r_[rng.normal([-2, -2], 1, (40, 2)), rng.normal([2, 2], 1, (40, 2))]
y = np.r_[-np.ones(40), np.ones(40)]

w, b, snapshots, errors = np.zeros(2), 0.0, [], []
for epoch in range(15):
    mistakes = 0
    for xi, yi in zip(X, y):
        if yi * (xi @ w + b) <= 0:
            w += yi * xi
            b += yi
            mistakes += 1
            if len(snapshots) < 6:
                snapshots.append((w.copy(), b))
    errors.append(mistakes)
    if mistakes == 0:
        break
print(f"converged after {len(errors)} epochs; w={w.round(2)}, b={b}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(*X.T, c=y, cmap="coolwarm", edgecolor="w", s=35)
xs = np.array([-5, 5])
for i, (wi, bi) in enumerate(snapshots):
    ax[0].plot(xs, -(wi[0] * xs + bi) / wi[1], color="#9aa0a6", alpha=0.4 + i * 0.1)
ax[0].plot(xs, -(w[0] * xs + b) / w[1], color="k", lw=2.5, label="final")
ax[0].set(xlim=(-5, 5), ylim=(-5, 5), title="Boundary moves after each mistake")
ax[0].legend()
ax[1].bar(range(1, len(errors) + 1), errors, color="#1a73e8")
ax[1].set(title="Mistakes per epoch", xlabel="epoch")
plt.show()
