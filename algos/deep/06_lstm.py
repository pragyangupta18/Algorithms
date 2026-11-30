# title: LSTM Cell Explained
# family: RNN
# level: Advanced
# summary: Open the gates of a Long Short-Term Memory cell and watch it remember and forget.
# idea: An LSTM keeps a cell state c that information can flow through almost unchanged. Three gates decide what to forget (f), what to write (i) and what to expose (o): c_t = f·c_{t-1} + i·g, h_t = o·tanh(c_t). This additive path is what fixes vanishing gradients.
# pros: Long-range memory | Stable gradients
# cons: 4× the parameters of an RNN | Sequential | Largely replaced by Transformers
# tags: gates, cell state, memory
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
H = 6
sig = lambda z: 1 / (1 + np.exp(-z))
Wf, Wi, Wg, Wo = [rng.normal(0, 1.2, (1 + H, H)) for _ in range(4)]
bf = np.full(H, 1.0)  # forget-gate bias of 1 = remember by default

T = 60
x = np.zeros(T)
x[8] = 2.0
x[35:38] = -1.5  # two bursts of input
h = np.zeros(H)
c = np.zeros(H)
rec = {k: [] for k in "fiogch"}
for t in range(T):
    z = np.r_[x[t], h]
    f, i, g, o = sig(z @ Wf + bf), sig(z @ Wi), np.tanh(z @ Wg), sig(z @ Wo)
    c = f * c + i * g
    h = o * np.tanh(c)
    for k, v in zip("fiogch", (f, i, o, g, c, h)):
        rec[k].append(v.copy())
rec = {k: np.array(v) for k, v in rec.items()}

fig, ax = plt.subplots(2, 3, figsize=(14, 6.2))
ax[0, 0].plot(x, color="#ea4335")
ax[0, 0].set_title("Input sequence (two bursts)")
for a, (k, name) in zip(
    ax.ravel()[1:],
    [
        ("f", "Forget gate f"),
        ("i", "Input gate i"),
        ("o", "Output gate o"),
        ("c", "Cell state c"),
        ("h", "Hidden state h"),
    ],
):
    im = a.imshow(
        rec[k].T,
        aspect="auto",
        cmap="RdBu_r" if k in "ch" else "viridis",
        vmin=-1.5 if k in "ch" else 0,
        vmax=1.5 if k in "ch" else 1,
    )
    a.set(title=name, xlabel="time step", ylabel="unit")
    a.grid(False)
    plt.colorbar(im, ax=a)
plt.tight_layout()
plt.show()
print("mean forget-gate value:", rec["f"].mean().round(3), " (close to 1 = long memory)")
