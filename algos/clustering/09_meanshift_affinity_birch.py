# title: Mean Shift, Affinity Propagation & BIRCH
# family: Other
# level: Advanced
# summary: Three clusterers that choose the number of clusters (or scale) for you.
# idea: Mean Shift climbs the density gradient so points converge to modes. Affinity Propagation passes "responsibility/availability" messages until exemplars emerge. BIRCH summarises data in a compact CF-tree for single-pass, streaming-friendly clustering.
# pros: No k required (MS, AP) | BIRCH scales | Exemplars are real points (AP)
# cons: Mean Shift O(n²) | AP O(n²) memory | Bandwidth/preference tuning
# tags: mean shift, affinity propagation, birch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift, estimate_bandwidth, AffinityPropagation, Birch

X, _ = make_blobs(300, centers=4, cluster_std=0.9, random_state=5)
bw = estimate_bandwidth(X, quantile=0.2)
ms = MeanShift(bandwidth=bw).fit(X)
ap = AffinityPropagation(random_state=0, damping=0.8).fit(X)
bi = Birch(n_clusters=None, threshold=1.0).fit(X)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (n, lab, cen) in zip(
    ax,
    [
        ("Mean Shift", ms.labels_, ms.cluster_centers_),
        ("Affinity Propagation", ap.labels_, ap.cluster_centers_),
        ("BIRCH", bi.labels_, bi.subcluster_centers_),
    ],
):
    a.scatter(*X.T, c=lab, cmap="tab10", s=14)
    a.scatter(
        *cen.T,
        c="k",
        marker="X" if n != "BIRCH" else ".",
        s=110 if n != "BIRCH" else 40,
        edgecolor="w",
    )
    a.set_title(f"{n}: {len(set(lab))} clusters")
plt.show()
