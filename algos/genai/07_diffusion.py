# title: Diffusion Model (DDPM)
# family: Image / data generation
# level: Advanced
# summary: Learn to remove noise step by step, then generate new data by denoising pure noise.
# idea: Forward process: gradually add Gaussian noise to data until only noise is left (this has a closed form). Reverse process: train a network to predict the noise that was added at a random step t. To generate, start from pure noise and repeatedly subtract the predicted noise (DDPM sampling). Stable Diffusion and DALL-E work this way, in a compressed image space and with text conditioning. Here a small NumPy network learns a 2-D two-moons distribution.
# pros: Stable training | State-of-the-art image quality | Easy conditioning
# cons: Many sampling steps (slow) | Needs a lot of compute at scale
# complexity: Sampling: T network evaluations per sample
# tags: diffusion, DDPM, denoising, score, noise schedule
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

rng = np.random.default_rng(0)
data = make_moons(2500, noise=0.06, random_state=0)[0]
data = (data - data.mean(0)) / data.std(0)
T = 40
betas = np.linspace(1e-3, 0.18, T)
alphas = 1 - betas
abar = np.cumprod(alphas)

# network: input (x, y, t/T) -> hidden -> hidden -> predicted noise (2)
H = 96
W1 = rng.normal(0, 0.5, (9, H))
b1 = np.zeros(H)
W2 = rng.normal(0, 0.15, (H, H))
b2 = np.zeros(H)
W3 = rng.normal(0, 0.1, (H, 2))
b3 = np.zeros(2)
params = [W1, b1, W2, b2, W3, b3]
mom = [np.zeros_like(p) for p in params]
vel = [np.zeros_like(p) for p in params]


def feats(x, t):
    tt = (t / T)[:, None]
    f = [np.sin(tt * np.pi * k) for k in (1, 2, 4)] + [np.cos(tt * np.pi * k) for k in (1, 2, 4)]
    return np.hstack([x, tt, *f])


def net(x, t, keep=False):
    inp = feats(x, t)
    h1 = inp @ W1 + b1
    a1 = h1 * (1 / (1 + np.exp(-h1)))  # SiLU
    h2 = a1 @ W2 + b2
    a2 = h2 * (1 / (1 + np.exp(-h2)))
    out = a2 @ W3 + b3
    return (out, (inp, h1, a1, h2, a2)) if keep else out


def dsilu(h):
    s = 1 / (1 + np.exp(-h))
    return s * (1 + h * (1 - s))


losses = []
step = 0
for step in range(1, 2501):
    ix = rng.integers(0, len(data), 256)
    x0 = data[ix]
    t = rng.integers(0, T, 256)
    eps = rng.normal(size=x0.shape)
    xt = np.sqrt(abar[t])[:, None] * x0 + np.sqrt(1 - abar[t])[:, None] * eps
    out, (inp, h1, a1, h2, a2) = net(xt, t, True)
    err = out - eps
    losses.append((err**2).mean())
    d3 = 2 * err / err.size
    g3 = a2.T @ d3
    gb3 = d3.sum(0)
    d2 = (d3 @ W3.T) * dsilu(h2)
    g2 = a1.T @ d2
    gb2 = d2.sum(0)
    d1 = (d2 @ W2.T) * dsilu(h1)
    g1 = inp.T @ d1
    gb1 = d1.sum(0)
    for i, (p, g) in enumerate(zip(params, [g1, gb1, g2, gb2, g3, gb3])):
        mom[i] = 0.9 * mom[i] + 0.1 * g
        vel[i] = 0.999 * vel[i] + 0.001 * g * g
        p -= 2e-3 * (mom[i] / (1 - 0.9**step)) / (np.sqrt(vel[i] / (1 - 0.999**step)) + 1e-8)
print(f"denoising loss {np.mean(losses[:50]):.3f} -> {np.mean(losses[-50:]):.3f} (predicting pure noise = 1.0)")


def sample(n, snaps=()):
    x = rng.normal(size=(n, 2))
    saved = {}
    for t in reversed(range(T)):
        if t in snaps:
            saved[t] = x.copy()
        eps = net(x, np.full(n, t))
        x = (x - betas[t] / np.sqrt(1 - abar[t]) * eps) / np.sqrt(alphas[t])
        if t > 0:
            x += np.sqrt(betas[t]) * rng.normal(size=x.shape)
    saved[-1] = x
    return x, saved


gen, saved = sample(1500, snaps=(39, 30, 20, 10, 5))


def nn_dist(a, b):
    return np.mean([np.sqrt(((b - p) ** 2).sum(1)).min() for p in a[:300]])


print(f"mean distance of generated points to the real data: {nn_dist(gen, data):.3f} (noise start: {nn_dist(saved[39], data):.3f})")

fig, ax = plt.subplots(2, 4, figsize=(14, 6.6))
ax[0, 0].scatter(*data.T, s=3)
ax[0, 0].set_title("Real data")
for i, tt in enumerate([5, 15, 30]):
    xt = np.sqrt(abar[tt]) * data + np.sqrt(1 - abar[tt]) * rng.normal(size=data.shape)
    ax[0, i + 1].scatter(*xt.T, s=3, c="C1")
    ax[0, i + 1].set_title(f"Forward: noised to t={tt}")
for a_, (t_, ttl) in zip(ax[1, :3], [(39, "Reverse: start = noise"), (20, "t=20"), (5, "t=5")]):
    a_.scatter(*saved[t_].T, s=3, c="C2")
    a_.set_title(ttl)
ax[1, 3].scatter(*gen.T, s=3, c="C3")
ax[1, 3].set_title("Generated samples")
for a_ in ax.ravel():
    a_.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
plt.tight_layout()
plt.show()
