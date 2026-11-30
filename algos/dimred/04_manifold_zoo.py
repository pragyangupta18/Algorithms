# title: Manifold Zoo: Isomap, LLE, MDS & Spectral Embedding
# family: Manifold learning
# level: Advanced
# summary: Unroll a Swiss roll with five different manifold learners.
# idea: Data often lies on a low-dimensional curved sheet inside a high-dimensional space. Isomap preserves geodesic (along-the-sheet) distances, LLE preserves local linear reconstructions, MDS preserves all pairwise distances, Spectral Embedding uses the graph Laplacian.
# pros: Recover non-linear geometry | Intuitive pictures
# cons: Sensitive to neighbourhood size and noise | No easy out-of-sample mapping for some
# tags: swiss roll, isomap, LLE, MDS
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding
from sklearn.decomposition import PCA

X, t = make_swiss_roll(900, noise=0.05, random_state=0)
methods = {
    "PCA": PCA(2),
    "Isomap": Isomap(n_neighbors=12, n_components=2),
    "LLE": LocallyLinearEmbedding(n_neighbors=12, n_components=2, random_state=0),
    "MDS": MDS(2, n_init=1, max_iter=100, random_state=0, normalized_stress="auto"),
    "Spectral": SpectralEmbedding(2, n_neighbors=12, random_state=0),
}
fig = plt.figure(figsize=(15, 3.6))
ax = fig.add_subplot(1, 6, 1, projection="3d")
ax.scatter(*X.T, c=t, cmap="Spectral", s=4)
ax.set_title("Swiss roll (3-D)")
ax.view_init(8, -75)
for i, (n, m) in enumerate(methods.items(), 2):
    Z = m.fit_transform(X[:600] if n == "MDS" else X)
    a = fig.add_subplot(1, 6, i)
    a.scatter(*Z.T, c=(t[:600] if n == "MDS" else t), cmap="Spectral", s=4)
    a.set_title(n)
    a.set(xticks=[], yticks=[])
plt.show()
