# title: t-SNE
# family: Manifold learning
# level: Intermediate
# summary: Reveal local clusters in high-dimensional data by matching neighbour probabilities in 2-D.
# idea: t-SNE turns distances into probabilities of being neighbours in high-D, then arranges points in 2-D so those probabilities match, using a heavy-tailed Student-t to avoid crowding. Perplexity roughly controls how many neighbours each point "sees".
# pros: Stunning cluster separation | Captures non-linear structure
# cons: Distances between clusters are meaningless | Slow | Non-deterministic | Perplexity-sensitive
# complexity: O(n log n) Barnes-Hut
# tags: manifold, visualisation, perplexity
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

d = load_digits()
X, y = d.data[:300], d.target[:300]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
ax[0].scatter(*PCA(2).fit_transform(X).T, c=y, cmap="tab10", s=6)
ax[0].set_title("PCA (for contrast)")
for a, p in zip(ax[1:], (5, 30, 60)):
    Z = TSNE(2, perplexity=p, init="pca", random_state=0, max_iter=300).fit_transform(X)
    a.scatter(*Z.T, c=y, cmap="tab10", s=6)
    a.set_title(f"t-SNE perplexity={p}")
plt.show()
