# title: DBSCAN
# family: Density-based
# level: Intermediate
# summary: Grow clusters from dense regions; sparse points become noise.
# idea: A core point has at least min_samples neighbours within radius ε. Clusters are chains of core points plus their border neighbours; everything else is noise. It finds arbitrary shapes and needs no k.
# pros: Arbitrary shapes | Detects outliers | No k needed
# cons: Struggles with varying density | Sensitive to ε | Poor in high dimensions
# complexity: O(n log n) with an index
# tags: density, noise, epsilon
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_blobs
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

X, _ = make_moons(400, noise=0.07, random_state=0)
X = np.r_[X, np.random.default_rng(0).uniform(-1.5, 2.5, (25, 2))]  # noise points

db = DBSCAN(eps=0.17, min_samples=5).fit(X)
print("clusters:", len(set(db.labels_) - {-1}), " noise points:", (db.labels_ == -1).sum())

fig, ax = plt.subplots(1, 4, figsize=(15, 3.7))
ax[0].scatter(*X.T, c=KMeans(2, n_init=5, random_state=0).fit_predict(X), cmap="coolwarm", s=12)
ax[0].set_title("K-Means fails here")
core = np.zeros(len(X), bool)
core[db.core_sample_indices_] = True
col = np.where(db.labels_ == -1, -1, db.labels_)
ax[1].scatter(*X[col == -1].T, c="#9aa0a6", marker="x", s=18, label="noise")
ax[1].scatter(
    *X[(col >= 0) & core].T, c=col[(col >= 0) & core], cmap="coolwarm", s=16, label="core"
)
ax[1].scatter(
    *X[(col >= 0) & ~core].T, c=col[(col >= 0) & ~core], cmap="coolwarm", s=8, label="border"
)
ax[1].set_title("DBSCAN (ε=0.17, min=5)")
ax[1].legend(loc="upper right", fontsize=7)
d = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1])
ax[2].plot(d)
ax[2].axhline(0.17, color="#ea4335", ls="--")
ax[2].set(title="k-distance plot (pick the knee)", xlabel="points sorted")
for e in (0.05, 0.4):
    pass
lab2 = DBSCAN(eps=0.05, min_samples=5).fit_predict(X)
ax[3].scatter(*X.T, c=lab2, cmap="tab20", s=12)
ax[3].set_title(f"ε too small → {len(set(lab2)) - 1} clusters")
plt.show()
