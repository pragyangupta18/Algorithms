# title: Clustering Algorithms Compared
# family: Comparison
# level: Beginner
# summary: Seven algorithms on five datasets, so you can see which one wins when.
# idea: Every clusterer encodes a different notion of "cluster": centroids, linkage, density, probability, graph. The shape of your data decides which notion fits. Numbers in the corner are runtimes.
# pros: Quick intuition for algorithm choice
# cons: 2-D toy data only
# tags: comparison, benchmark
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn import cluster, mixture
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler

rng = np.random.RandomState(0)
aniso = make_blobs(300, random_state=170)[0] @ [[0.6, -0.6], [-0.4, 0.8]]
varied = make_blobs(300, cluster_std=[1.0, 2.5, 0.5], random_state=170)[0]
data = {
    "circles": make_circles(300, factor=0.5, noise=0.05, random_state=1)[0],
    "moons": make_moons(300, noise=0.07, random_state=1)[0],
    "blobs": make_blobs(300, random_state=8)[0],
    "aniso": aniso,
    "varied": varied,
}
algos = {
    "KMeans": lambda k: cluster.KMeans(k, n_init=5, random_state=0),
    "Agglo-Ward": lambda k: cluster.AgglomerativeClustering(k, linkage="ward"),
    "Agglo-Single": lambda k: cluster.AgglomerativeClustering(k, linkage="single"),
    "DBSCAN": lambda k: cluster.DBSCAN(eps=0.3),
    "Spectral": lambda k: cluster.SpectralClustering(
        k, affinity="nearest_neighbors", random_state=0
    ),
    "GMM": lambda k: mixture.GaussianMixture(k, random_state=0),
    "Birch": lambda k: cluster.Birch(n_clusters=k),
}
ks = {"circles": 2, "moons": 2, "blobs": 3, "aniso": 3, "varied": 3}
fig, axes = plt.subplots(len(data), len(algos), figsize=(2.1 * len(algos), 2.0 * len(data)))
for r, (dn, X) in enumerate(data.items()):
    X = StandardScaler().fit_transform(X)
    for c, (an, mk) in enumerate(algos.items()):
        t = time.time()
        m = mk(ks[dn])
        lab = m.fit_predict(X)
        dt = time.time() - t
        axes[r, c].scatter(*X.T, c=lab, cmap="tab10", s=5)
        axes[r, c].set(xticks=[], yticks=[])
        axes[r, c].grid(False)
        axes[r, c].text(
            0.97, 0.03, f"{dt:.2f}s", transform=axes[r, c].transAxes, ha="right", fontsize=8
        )
        if r == 0:
            axes[r, c].set_title(an, fontsize=9)
    axes[r, 0].set_ylabel(dn)
plt.tight_layout()
plt.show()
