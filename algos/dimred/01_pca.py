# title: PCA (Principal Component Analysis)
# family: Linear
# level: Beginner
# summary: Rotate the data onto the directions of greatest variance and keep the top few.
# idea: Centre the data, compute the covariance matrix, and take its eigenvectors. The first component points along the most spread-out direction, the second is orthogonal to it, and so on. Keeping the top k gives the best linear k-dimensional summary.
# pros: Fast and deterministic | Removes correlation | Great for denoising
# cons: Linear only | Sensitive to scale | Components are hard to interpret
# complexity: O(n·d² + d³)
# tags: eigenvectors, variance, SVD
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

rng = np.random.default_rng(0)
X2 = rng.multivariate_normal([0, 0], [[3, 2.2], [2.2, 2]], 250)
pca2 = PCA(2).fit(X2)

digits = load_digits()
pca = PCA().fit(digits.data)
Z = PCA(2).fit_transform(digits.data)
cum = np.cumsum(pca.explained_variance_ratio_)
print(f"components for 95% variance: {np.searchsorted(cum, .95) + 1} of {digits.data.shape[1]}")

fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
ax[0].scatter(*X2.T, s=10, alpha=0.6)
for v, l in zip(pca2.components_, pca2.explained_variance_):
    ax[0].arrow(0, 0, *(v * 2 * np.sqrt(l)), color="#ea4335", width=0.05, length_includes_head=True)
ax[0].set(title="Principal axes", aspect="equal")
sc = ax[1].scatter(*Z.T, c=digits.target, cmap="tab10", s=6)
ax[1].set_title("Digits projected to 2-D")
plt.colorbar(sc, ax=ax[1])
ax[2].plot(cum, lw=2)
ax[2].axhline(0.95, ls="--", color="#9aa0a6")
ax[2].set(title="Cumulative explained variance", xlabel="components")
for i, k in enumerate((2, 10, 40)):
    p = PCA(k).fit(digits.data)
    rec = p.inverse_transform(p.transform(digits.data[:1]))
    ax[3].imshow(rec.reshape(8, 8), extent=(i * 9, i * 9 + 8, 0, 8), cmap="gray_r")
ax[3].imshow(digits.data[0].reshape(8, 8), extent=(27, 35, 0, 8), cmap="gray_r")
ax[3].set(
    xlim=(0, 35),
    ylim=(0, 8),
    xticks=[4, 13, 22, 31],
    xticklabels=["k=2", "k=10", "k=40", "original"],
    yticks=[],
    title="Reconstruction",
)
ax[3].grid(False)
plt.show()
