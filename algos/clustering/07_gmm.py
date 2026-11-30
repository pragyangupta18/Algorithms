# title: Gaussian Mixture Model (EM)
# family: Model-based
# level: Intermediate
# summary: Soft clustering: every point belongs to every cluster with some probability.
# idea: Assume data comes from k Gaussians. EM alternates an E-step (compute each point's responsibility for each Gaussian) and an M-step (re-estimate means, covariances, weights). BIC picks the number of components.
# pros: Soft assignments | Elliptical clusters | Generative model
# cons: Can converge to local optimum | Needs k | Sensitive to init
# complexity: O(n·k·d²) per iteration
# tags: EM, soft clustering, BIC, probabilistic
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
X = np.r_[
    rng.multivariate_normal([0, 0], [[2, 1.6], [1.6, 1.5]], 200),
    rng.multivariate_normal([5, 1], [[1, -0.6], [-0.6, 1.2]], 200),
    rng.multivariate_normal([2, 5], [[0.8, 0], [0, 0.3]], 150),
]


def draw(a, gm):
    for m, c in zip(gm.means_, gm.covariances_):
        v, w = np.linalg.eigh(c)
        ang = np.degrees(np.arctan2(w[1, 1], w[0, 1]))
        for s in (1, 2):
            a.add_patch(
                Ellipse(
                    m,
                    2 * s * np.sqrt(v[1]),
                    2 * s * np.sqrt(v[0]),
                    angle=ang,
                    fill=False,
                    lw=2,
                    color="k",
                )
            )


gm = GaussianMixture(3, random_state=0).fit(X)
P = gm.predict_proba(X)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
ax[0].scatter(*X.T, c=KMeans(3, n_init=5, random_state=0).fit_predict(X), cmap="tab10", s=12)
ax[0].set_title("K-Means (hard, spherical)")
ax[1].scatter(*X.T, c=gm.predict(X), cmap="tab10", s=12)
draw(ax[1], gm)
ax[1].set_title("GMM (elliptical)")
ax[2].scatter(*X.T, c=P, s=12)
ax[2].set_title("Soft membership (RGB = probabilities)")
ks = range(1, 8)
bic = [GaussianMixture(k, random_state=0, n_init=3).fit(X).bic(X) for k in ks]
ax[3].plot(ks, bic, "o-")
ax[3].set(title="BIC (lower is better)", xlabel="components")
print("best k by BIC:", list(ks)[int(np.argmin(bic))])
plt.show()
