# title: Spectral Clustering
# family: Graph-based
# level: Advanced
# summary: Build a similarity graph and cluster using eigenvectors of its Laplacian.
# idea: Connect each point to its neighbours, form the graph Laplacian, take its smallest eigenvectors as a new embedding, then run K-Means there. Clusters that are connected but not convex become linearly separable.
# pros: Finds non-convex clusters | Strong theory (graph cuts)
# cons: O(n³) eigen-decomposition | Needs k and affinity parameters
# complexity: O(n³) (dense)
# tags: laplacian, eigenvectors, graph cut
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.neighbors import kneighbors_graph

X, _ = make_circles(300, factor=0.4, noise=0.05, random_state=0)
A = kneighbors_graph(X, 10, include_self=False)
A = 0.5 * (A + A.T)
W = A.toarray()
L = np.diag(W.sum(1)) - W
vals, vecs = np.linalg.eigh(L)
emb = vecs[:, :2]
lab_scratch = KMeans(2, n_init=5, random_state=0).fit_predict(vecs[:, 1:2])
lab_sk = SpectralClustering(
    2, affinity="nearest_neighbors", n_neighbors=10, random_state=0
).fit_predict(X)
lab_km = KMeans(2, n_init=5, random_state=0).fit_predict(X)
print("smallest Laplacian eigenvalues:", vals[:4].round(4), " (≈0 ⇒ connected components)")

fig, ax = plt.subplots(1, 4, figsize=(15, 3.7))
ax[0].scatter(*X.T, c=lab_km, cmap="coolwarm", s=12)
ax[0].set_title("K-Means")
ax[1].scatter(*X.T, c=lab_sk, cmap="coolwarm", s=12)
ax[1].set_title("Spectral (sklearn)")
rows, cols = np.nonzero(np.triu(W))
for i, j in zip(rows[::3], cols[::3]):
    ax[2].plot(*X[[i, j]].T, color="#dadce0", lw=0.5)
ax[2].scatter(*X.T, c=lab_scratch, cmap="coolwarm", s=10, zorder=3)
ax[2].set_title("Neighbour graph + from-scratch")
ax[3].scatter(vecs[:, 1], vecs[:, 2], c=lab_scratch, cmap="coolwarm", s=12)
ax[3].set(title="Spectral embedding (eigvec 2 vs 3)")
plt.show()
