# title: OPTICS & HDBSCAN
# family: Density-based
# level: Advanced
# summary: Density clustering that copes with clusters of different densities.
# idea: OPTICS orders points by reachability distance; valleys in the reachability plot are clusters, so you can extract many ε at once. HDBSCAN builds a hierarchy over all ε and keeps the most stable clusters.
# pros: Handles varying density | Fewer parameters than DBSCAN | Reachability plot is informative
# cons: Slower than DBSCAN | Plot needs interpretation
# tags: reachability, hdbscan, varying density
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS, DBSCAN, HDBSCAN

X, _ = make_blobs(
    [150, 150, 150], centers=[[0, 0], [5, 5], [10, 0]], cluster_std=[0.4, 1.2, 2.2], random_state=0
)

opt = OPTICS(min_samples=15, xi=0.05).fit(X)
hdb = HDBSCAN(min_cluster_size=20).fit(X)
db = DBSCAN(eps=0.6, min_samples=10).fit(X)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.7))
ax[0].scatter(*X.T, c=db.labels_, cmap="tab10", s=12)
ax[0].set_title(f"DBSCAN: {len(set(db.labels_) - {-1})} clusters")
ax[1].scatter(*X.T, c=opt.labels_, cmap="tab10", s=12)
ax[1].set_title(f"OPTICS: {len(set(opt.labels_) - {-1})} clusters")
ax[2].scatter(*X.T, c=hdb.labels_, cmap="tab10", s=12)
ax[2].set_title(f"HDBSCAN: {len(set(hdb.labels_) - {-1})} clusters")
r = opt.reachability_[opt.ordering_]
r[~np.isfinite(r)] = np.nanmax(r[np.isfinite(r)])
ax[3].bar(
    range(len(r)),
    r,
    width=1,
    color=plt.cm.tab10(
        np.where(opt.labels_[opt.ordering_] < 0, 9, opt.labels_[opt.ordering_] % 10)
    ),
)
ax[3].set(title="OPTICS reachability plot (valleys = clusters)")
plt.show()
