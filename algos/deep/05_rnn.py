# title: Recurrent Neural Network (from scratch)
# family: RNN
# level: Advanced
# summary: A network with memory: it reads a sequence one step at a time and carries a hidden state.
# idea: At each step h_t = tanh(Wx·x_t + Wh·h_{t-1} + b). The same weights are reused at every time step, and training uses backpropagation through time (BPTT). Here the RNN learns to predict the next value of a noisy sine wave.
# pros: Handles variable-length sequences | Shares weights across time
# cons: Vanishing/exploding gradients | Hard to parallelise | Short memory
# tags: BPTT, sequence, hidden state, time series
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
t = np.arange(0, 36, 0.3)
series = np.sin(t) + 0.5 * np.sin(2.3 * t)
L, H = 16, 20
Xs = np.array([series[i : i + L] for i in range(len(series) - L - 1)])
Ys = np.array([series[i + 1 : i + L + 1] for i in range(len(series) - L - 1)])
split = int(0.75 * len(Xs))
Wx = rng.normal(0, 0.3, (1, H))
Wh = rng.normal(0, 0.3, (H, H))
b = np.zeros(H)
Wy = rng.normal(0, 0.3, (H, 1))
by = 0.0


def run(x, keep=False):
    h = np.zeros(H)
    hs, out = [h], []
    for s in range(L):
        h = np.tanh(x[s] * Wx[0] + h @ Wh + b)
        hs.append(h)
        out.append(h @ Wy[:, 0] + by)
    return (np.array(out), hs) if keep else np.array(out)


loss_hist = []
for epoch in range(25):
    tot = 0
    for i in rng.permutation(split):
        x, y = Xs[i], Ys[i]
        out, hs = run(x, True)
        err = out - y
        tot += (err**2).mean()
        gWx, gWh, gb, gWy, gby = (
            np.zeros_like(Wx),
            np.zeros_like(Wh),
            np.zeros_like(b),
            np.zeros_like(Wy),
            0.0,
        )
        dh_next = np.zeros(H)
        for s in reversed(range(L)):
            dy = 2 * err[s] / L
            gWy[:, 0] += dy * hs[s + 1]
            gby += dy
            dh = dy * Wy[:, 0] + dh_next
            da = dh * (1 - hs[s + 1] ** 2)
            gWx[0] += da * x[s]
            gWh += np.outer(hs[s], da)
            gb += da
            dh_next = da @ Wh.T
        for p, g in ((Wx, gWx), (Wh, gWh), (b, gb), (Wy, gWy)):
            p -= 0.02 * np.clip(g, -1, 1)
        by -= 0.02 * gby
    loss_hist.append(tot / split)
print(f"train MSE {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}")

# free-running forecast: seed with real data, then feed predictions back in
seed = list(series[split * 1 : split * 1 + L])
pred = []
for _ in range(120):
    nxt = run(np.array(seed[-L:]))[-1]
    pred.append(nxt)
    seed.append(nxt)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].plot(loss_hist)
ax[0].set(title="Training loss (BPTT)", xlabel="epoch", yscale="log")
ax[1].plot(series[split + L : split + L + 120 + 1], label="truth")
ax[1].plot(pred, label="RNN forecast")
ax[1].legend()
ax[1].set_title("Multi-step forecast")
plt.show()
