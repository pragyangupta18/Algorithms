# title: Divisive Hierarchical (Top-Down) Clustering
# family: Hierarchical
# level: Advanced
# summary: Start with one big cluster and recursively split it, the opposite of agglomerative.
# idea: Begin with all points in a single cluster. Repeatedly pick the cluster with the largest diameter/variance and split it in two with 2-means. The sequence of splits forms a tree you can stop at any depth.
# pros: Can be cheaper when only top levels are needed | Global view first
# cons: Greedy splits cannot be undone | Less common in libraries
# tags: divisive, top-down, bisecting
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(300, centers=6, cluster_std=0.9, random_state=11)
clusters = [np.arange(len(X))]
snapshots = [[c.copy() for c in clusters]]
for _ in range(5):
    sse = [((X[c] - X[c].mean(0)) ** 2).sum() for c in clusters]
    worst = int(np.argmax(sse))
    idx = clusters.pop(worst)
    lab = KMeans(2, n_init=5, random_state=0).fit_predict(X[idx])
    clusters += [idx[lab == 0], idx[lab == 1]]
    snapshots.append([c.copy() for c in clusters])

fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for a, snap in zip(ax.ravel(), snapshots):
    for j, c in enumerate(snap):
        a.scatter(*X[c].T, s=14, color=plt.cm.tab10(j))
    a.set_title(f"{len(snap)} cluster{'s' if len(snap) > 1 else ''}")
plt.tight_layout()
plt.show()
