# title: Hierarchical Clustering (Agglomerative)
# family: Hierarchical
# level: Intermediate
# summary: Merge the two closest clusters again and again, then read the dendrogram at any height.
# idea: Start with every point as its own cluster. Repeatedly merge the closest pair. The linkage defines "closest": single (nearest points, chains), complete (farthest points, compact), average, or Ward (minimise variance increase). Cutting the dendrogram gives k clusters.
# pros: No need to fix k up-front | Dendrogram shows structure | Any distance metric
# cons: O(n²) memory | Merges are irreversible | Sensitive to linkage choice
# complexity: O(n² log n)
# tags: dendrogram, linkage, agglomerative
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import AgglomerativeClustering

X, _ = make_blobs(40, centers=3, cluster_std=1.0, random_state=4)
fig, ax = plt.subplots(2, 4, figsize=(15, 6.4))
for j, method in enumerate(["single", "complete", "average", "ward"]):
    Z = linkage(X, method)
    dendrogram(
        Z,
        ax=ax[0, j],
        no_labels=True,
        color_threshold=Z[-3, 2] - 1e-9,
        above_threshold_color="#9aa0a6",
    )
    ax[0, j].set_title(f"{method} linkage")
    ax[0, j].grid(False)
    lab = fcluster(Z, 3, "maxclust")
    ax[1, j].scatter(*X.T, c=lab, cmap="tab10", s=26)
    ax[1, j].set_title("cut at 3 clusters")
plt.tight_layout()
plt.show()

# Linkage matters on non-convex shapes
M, _ = make_moons(200, noise=0.06, random_state=0)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.5))
for a, method in zip(ax, ["single", "complete", "average", "ward"]):
    lab = AgglomerativeClustering(2, linkage=method).fit_predict(M)
    a.scatter(*M.T, c=lab, cmap="coolwarm", s=14)
    a.set_title(f"{method} on two moons")
plt.show()
