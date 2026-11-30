# title: K-Medoids, Mini-Batch & Bisecting K-Means
# family: Centroid-based
# level: Intermediate
# summary: Variants of K-Means that trade speed, robustness and structure.
# idea: K-Medoids uses real data points as centres (robust to outliers). Mini-Batch K-Means updates from small random batches (huge speed-up). Bisecting K-Means repeatedly splits the worst cluster, giving a hierarchy-like divisive result.
# pros: Medoids resist outliers | Mini-batch scales to millions | Bisecting is deterministic-ish
# cons: Medoids are O(n²) | Mini-batch slightly worse quality
# tags: pam, mini-batch, bisecting
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, MiniBatchKMeans, BisectingKMeans
from sklearn.metrics import pairwise_distances

X, _ = make_blobs(600, centers=3, cluster_std=1.0, random_state=1)
X = np.r_[X, [[14, 14], [15, 13], [13.5, 15]]]  # outliers


def kmedoids(X, k, iters=30, seed=0):
    D = pairwise_distances(X)
    rng = np.random.default_rng(seed)
    med = rng.choice(len(X), k, replace=False)
    for _ in range(iters):
        lab = D[:, med].argmin(1)
        new = np.array(
            [
                np.flatnonzero(lab == j)[D[np.ix_(lab == j, lab == j)].sum(1).argmin()]
                for j in range(k)
            ]
        )
        if set(new) == set(med):
            break
        med = new
    return D[:, med].argmin(1), X[med]


results = {}
t = time.time()
results["K-Means"] = (lambda m: (m.labels_, m.cluster_centers_))(
    KMeans(3, n_init=10, random_state=0).fit(X)
)
results["K-Means"] += (time.time() - t,)
t = time.time()
l, c = kmedoids(X, 3)
results["K-Medoids"] = (l, c, time.time() - t)
t = time.time()
results["Mini-Batch"] = (lambda m: (m.labels_, m.cluster_centers_))(
    MiniBatchKMeans(3, n_init=3, random_state=0, batch_size=128).fit(X)
)
results["Mini-Batch"] += (time.time() - t,)
t = time.time()
results["Bisecting"] = (lambda m: (m.labels_, m.cluster_centers_))(
    BisectingKMeans(3, random_state=0).fit(X)
)
results["Bisecting"] += (time.time() - t,)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.7))
for a, (n, (l, c, dt)) in zip(ax, results.items()):
    a.scatter(*X.T, c=l, cmap="tab10", s=10)
    a.scatter(*c.T, c="k", marker="X", s=130, edgecolor="w")
    a.set_title(f"{n}  ({dt * 1000:.0f} ms)")
plt.show()
