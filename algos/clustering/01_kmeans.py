# title: K-Means
# family: Centroid-based
# level: Beginner
# summary: Alternate between assigning points to the nearest centre and moving centres to the mean.
# idea: Pick k centres. (1) assign each point to its nearest centre, (2) move each centre to the mean of its points. Repeat until nothing changes. It minimises within-cluster variance but can get stuck in local minima, so k-means++ seeding helps.
# pros: Fast and scalable | Simple | Works well on round clusters
# cons: Must choose k | Assumes spherical equal-size clusters | Sensitive to outliers and init
# complexity: O(n·k·d·t)
# tags: centroid, elbow, silhouette, from scratch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, _ = make_blobs(400, centers=4, cluster_std=1.1, random_state=7)

# --- K-Means from scratch, recording every iteration ---
rng = np.random.default_rng(0)
C = X[rng.choice(len(X), 4, replace=False)]
steps = []
for it in range(8):
    lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
    steps.append((lab.copy(), C.copy()))
    newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(4)])
    if np.allclose(newC, C):
        break
    C = newC
print(f"converged in {len(steps)} iterations")

fig, ax = plt.subplots(2, 4, figsize=(14, 6.4))
for a, i in zip(ax[0], [0, 1, 2, len(steps) - 1]):
    lab, c = steps[i]
    a.scatter(*X.T, c=lab, cmap="tab10", s=14)
    a.scatter(*c.T, c="k", marker="X", s=140, edgecolor="w")
    a.set_title(f"iteration {i + 1}")
ks = range(2, 10)
inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=5, random_state=0).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
ax[1, 0].plot(ks, inertia, "o-")
ax[1, 0].set(title="Elbow (inertia)", xlabel="k")
ax[1, 1].plot(ks, sil, "o-", color="#34a853")
ax[1, 1].set(title="Silhouette score", xlabel="k")
bad = KMeans(4, init="random", n_init=1, random_state=3).fit(X)
good = KMeans(4, init="k-means++", n_init=1, random_state=3).fit(X)
for a, m, t in [(ax[1, 2], bad, "random init"), (ax[1, 3], good, "k-means++ init")]:
    a.scatter(*X.T, c=m.labels_, cmap="tab10", s=14)
    a.scatter(*m.cluster_centers_.T, c="k", marker="X", s=120)
    a.set_title(f"{t}: inertia {m.inertia_:.0f}")
plt.tight_layout()
plt.show()
