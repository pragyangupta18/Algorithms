# title: Generative Adversarial Network (1-D)
# family: Generative
# level: Advanced
# summary: A forger and a detective train against each other until fakes look real.
# idea: The generator G maps noise z to samples; the discriminator D outputs the probability a sample is real. D is trained to tell real from fake, G is trained to fool D. At equilibrium G's distribution matches the data. Here both are tiny networks learning a two-peak distribution.
# pros: Sharp samples | No explicit likelihood needed
# cons: Unstable training | Mode collapse | Hard to evaluate
# tags: generator, discriminator, minimax, from scratch
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
real = lambda n: np.where(rng.random(n) < 0.5, rng.normal(-2, 0.5, n), rng.normal(2, 0.5, n))[
    :, None
]
H = 16
g1, gb1 = rng.normal(0, 0.5, (1, H)), np.zeros(H)
g2, gb2 = rng.normal(0, 0.5, (H, 1)), np.zeros(1)
d1, db1 = rng.normal(0, 0.5, (1, H)), np.zeros(H)
d2, db2 = rng.normal(0, 0.5, (H, 1)), np.zeros(1)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
lrelu = lambda z: np.where(z > 0, z, 0.2 * z)


def G(z):
    a = lrelu(z @ g1 + gb1)
    return a, a @ g2 + gb2


def D(x):
    a = lrelu(x @ d1 + db1)
    return a, sig(a @ d2 + db2)


snap = {}
B = 128
lr = 0.05
for step in range(4001):
    xr = real(B)
    z = rng.normal(0, 1, (B, 1))
    _, xf = G(z)
    # --- discriminator step (maximise log D(real) + log(1 - D(fake)))
    for x, lab in ((xr, 1.0), (xf, 0.0)):
        a, p = D(x)
        dz = (p - lab) / B
        gd2 = a.T @ dz
        gdb2 = dz.sum(0)
        da = (dz @ d2.T) * np.where(x @ d1 + db1 > 0, 1, 0.2)
        d1 -= lr * (x.T @ da)
        db1 -= lr * da.sum(0)
        d2 -= lr * gd2
        db2 -= lr * gdb2
    # --- generator step (maximise log D(G(z)))
    z = rng.normal(0, 1, (B, 1))
    ga, xf = G(z)
    a, p = D(xf)
    dz = (p - 1.0) / B
    dx = ((dz @ d2.T) * np.where(xf @ d1 + db1 > 0, 1, 0.2)) @ d1.T
    dga = (dx @ g2.T) * np.where(z @ g1 + gb1 > 0, 1, 0.2)
    g2 -= lr * ga.T @ dx
    gb2 -= lr * dx.sum(0)
    g1 -= lr * z.T @ dga
    gb1 -= lr * dga.sum(0)
    if step in (0, 500, 1500, 4000):
        snap[step] = G(rng.normal(0, 1, (2000, 1)))[1][:, 0]

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True, sharex=True)
for a, (s, v) in zip(ax, snap.items()):
    a.hist(real(2000)[:, 0], 50, density=True, alpha=0.35, label="real", color="#9aa0a6")
    a.hist(v, 50, density=True, alpha=0.6, label="generated", color="#ea4335")
    a.set_title(f"step {s}")
ax[0].legend()
ax[0].set_xlim(-5, 5)
plt.show()
print(
    "generated mean/std:",
    snap[4000].mean().round(2),
    snap[4000].std().round(2),
    "(real: 0.0 / 2.06)",
)
