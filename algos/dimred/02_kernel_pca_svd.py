# title: Kernel PCA, SVD & Random Projection
# family: Linear
# level: Intermediate
# summary: Extensions of PCA: curved projections, sparse matrices and cheap random maps.
# idea: Kernel PCA does PCA in a kernel-induced feature space so it can unfold circles. Truncated SVD works without centring (good for sparse text). Random projection preserves pairwise distances (Johnson-Lindenstrauss) with no training at all.
# pros: Handles non-linear structure (kPCA) | Scales to sparse data (SVD) | Super fast (RP)
# cons: kPCA needs kernel tuning and O(n²) memory
# tags: kernel, SVD, Johnson-Lindenstrauss
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, load_digits
from sklearn.decomposition import PCA, KernelPCA, TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection
from sklearn.metrics import pairwise_distances

X, y = make_circles(400, factor=0.3, noise=0.05, random_state=0)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
ax[0].scatter(*X.T, c=y, cmap="coolwarm", s=10)
ax[0].set_title("Original")
ax[1].scatter(*PCA(2).fit_transform(X).T, c=y, cmap="coolwarm", s=10)
ax[1].set_title("PCA (no help)")
Zk = KernelPCA(2, kernel="rbf", gamma=8).fit_transform(X)
ax[2].scatter(*Zk.T, c=y, cmap="coolwarm", s=10)
ax[2].set_title("Kernel PCA (RBF) separates")

D = load_digits().data
d0 = pairwise_distances(D[:200]).ravel()
for k in (5, 20, 60):
    Dk = GaussianRandomProjection(k, random_state=0).fit_transform(D)
    dk = pairwise_distances(Dk[:200]).ravel()
    ax[3].scatter(d0[::40], dk[::40], s=4, alpha=0.5, label=f"{k} dims")
ax[3].plot([0, 60], [0, 60], "k--", lw=1)
ax[3].legend(markerscale=3)
ax[3].set(title="Random projection keeps distances", xlabel="original distance", ylabel="projected")
plt.show()
print(
    "TruncatedSVD explained variance (5 comps):",
    TruncatedSVD(5, random_state=0).fit(D).explained_variance_ratio_.sum().round(3),
)
