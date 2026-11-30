# title: Linear Regression from Scratch (Gradient Descent)
# family: Linear models
# level: Beginner
# summary: Learn the line step by step by following the slope of the loss.
# idea: Start with random weights, compute the gradient of mean squared error, and move a small step (learning rate) downhill. Repeat until the loss stops falling. This is the engine behind all of deep learning.
# pros: Scales to huge data | Works for any differentiable loss
# cons: Needs a learning rate | Slower than closed form on small data
# complexity: O(n·d) per epoch
# tags: gradient descent, optimisation, from scratch
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, 100)
y = 1.8 * X - 0.7 + rng.normal(0, 0.8, 100)


def train(lr, epochs=60):
    w, b, hist, ws = -2.0, 2.0, [], []
    for _ in range(epochs):
        err = w * X + b - y
        hist.append((err**2).mean())
        ws.append((w, b))
        w -= lr * 2 * (err * X).mean()
        b -= lr * 2 * err.mean()
    return w, b, hist, ws


fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
w, b, hist, ws = train(0.05)
ax[0].scatter(X, y, s=14, color="#9aa0a6")
xs = np.array([-3, 3])
for i in range(0, 60, 6):
    ax[0].plot(xs, ws[i][0] * xs + ws[i][1], color="#1a73e8", alpha=0.15 + i / 80)
ax[0].plot(xs, w * xs + b, color="#ea4335", lw=2.5)
ax[0].set_title("Line improving over epochs")
for lr in (0.005, 0.05, 0.2, 0.31):
    ax[1].plot(train(lr)[2], label=f"lr={lr}")
ax[1].set(yscale="log", title="Learning-rate effect", xlabel="epoch", ylabel="MSE")
ax[1].legend()
W, B = np.meshgrid(np.linspace(-3, 4, 80), np.linspace(-3, 3, 80))
L = ((W[..., None] * X + B[..., None] - y) ** 2).mean(-1)
ax[2].contourf(W, B, np.log(L), 30, cmap="Blues_r")
p = np.array(ws)
ax[2].plot(p[:, 0], p[:, 1], "o-", color="#ea4335", ms=3)
ax[2].set(title="Path on the loss surface", xlabel="w", ylabel="b")
print(f"learned w={w:.3f}, b={b:.3f}  (true 1.8, -0.7)")
plt.show()
