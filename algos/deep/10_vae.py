# title: Variational Autoencoder (VAE)
# family: Generative
# level: Advanced
# summary: An autoencoder with a probabilistic latent space you can sample from to generate new data.
# idea: The encoder outputs a mean μ and log-variance for each latent dimension. We sample z = μ + σ·ε (the reparameterisation trick so gradients flow) and decode. Loss = reconstruction error + KL divergence pulling the latent distribution toward N(0, I), which makes the space smooth and samplable.
# pros: Smooth latent space | Principled generative model | Stable to train
# cons: Blurrier samples than GANs
# tags: ELBO, KL divergence, reparameterisation, generative
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

X = load_digits().data / 16.0
y = load_digits().target
rng = np.random.default_rng(0)
Dn, Hn, Z = 64, 48, 2
We1 = rng.normal(0, 0.15, (Dn, Hn))
be1 = np.zeros(Hn)
Wmu = rng.normal(0, 0.1, (Hn, Z))
bmu = np.zeros(Z)
Wlv = rng.normal(0, 0.05, (Hn, Z))
blv = np.zeros(Z)
Wd1 = rng.normal(0, 0.3, (Z, Hn))
bd1 = np.zeros(Hn)
Wd2 = rng.normal(0, 0.15, (Hn, Dn))
bd2 = np.zeros(Dn)
params = [We1, be1, Wmu, bmu, Wlv, blv, Wd1, bd1, Wd2, bd2]
M = [np.zeros_like(p) for p in params]
Vv = [np.zeros_like(p) for p in params]
sig = lambda z: 1 / (1 + np.exp(-z))
step = 0
hist = []
for epoch in range(150):
    idx = rng.permutation(len(X))
    rec_tot = kl_tot = 0
    for s in range(0, len(X), 64):
        x = X[idx[s : s + 64]]
        n = len(x)
        step += 1
        h = np.tanh(x @ We1 + be1)
        mu = h @ Wmu + bmu
        lv = np.clip(h @ Wlv + blv, -6, 4)
        eps = rng.normal(size=mu.shape)
        z = mu + np.exp(0.5 * lv) * eps
        hd = np.tanh(z @ Wd1 + bd1)
        xr = sig(hd @ Wd2 + bd2)
        rec = -(x * np.log(xr + 1e-8) + (1 - x) * np.log(1 - xr + 1e-8)).sum() / n
        kl = (-0.5 * (1 + lv - mu**2 - np.exp(lv)).sum(1)).mean()
        rec_tot += rec
        kl_tot += kl
        dxr = (xr - x) / n
        gWd2 = hd.T @ dxr
        gbd2 = dxr.sum(0)
        dhd = (dxr @ Wd2.T) * (1 - hd**2)
        gWd1 = z.T @ dhd
        gbd1 = dhd.sum(0)
        dz = dhd @ Wd1.T
        dmu = dz + mu / n
        dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + 0.5 * (np.exp(lv) - 1) / n
        gWmu = h.T @ dmu
        gbmu = dmu.sum(0)
        gWlv = h.T @ dlv
        gblv = dlv.sum(0)
        dh = (dmu @ Wmu.T + dlv @ Wlv.T) * (1 - h**2)
        gWe1 = x.T @ dh
        gbe1 = dh.sum(0)
        for i, g in enumerate([gWe1, gbe1, gWmu, gbmu, gWlv, gblv, gWd1, gbd1, gWd2, gbd2]):
            M[i] = 0.9 * M[i] + 0.1 * g
            Vv[i] = 0.999 * Vv[i] + 0.001 * g * g
            params[i] -= (
                0.005 * (M[i] / (1 - 0.9**step)) / (np.sqrt(Vv[i] / (1 - 0.999**step)) + 1e-8)
            )
    hist.append((rec_tot / (len(X) / 64), kl_tot / (len(X) / 64)))
print(f"final reconstruction {hist[-1][0]:.1f}   KL {hist[-1][1]:.2f}")

mu_all = np.tanh(X @ We1 + be1) @ Wmu + bmu
decode = lambda z: sig(np.tanh(z @ Wd1 + bd1) @ Wd2 + bd2)
lim = np.percentile(np.abs(mu_all), 97)
g = np.linspace(-lim, lim, 12)
canvas = np.vstack(
    [np.hstack([decode(np.array([[a, b]]))[0].reshape(8, 8) for a in g]) for b in g[::-1]]
)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
ax[0].plot([h[0] for h in hist], label="reconstruction")
ax[0].plot([h[1] * 5 for h in hist], label="KL ×5")
ax[0].legend()
ax[0].set(title="ELBO terms", xlabel="epoch")
sc = ax[1].scatter(*mu_all.T, c=y, cmap="tab10", s=5)
ax[1].set_title("Latent space (coloured by digit)")
plt.colorbar(sc, ax=ax[1])
ax[2].imshow(canvas, cmap="gray_r")
ax[2].axis("off")
ax[2].set_title("Generated digits: walk the latent plane")
plt.show()
