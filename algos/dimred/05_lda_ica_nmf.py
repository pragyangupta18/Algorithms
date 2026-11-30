# title: LDA, ICA & NMF
# family: Linear
# level: Intermediate
# summary: Other ways to find useful low-dimensional structure: supervised, independent, parts-based.
# idea: LDA finds axes that best separate known classes. ICA separates mixed signals into statistically independent sources (the cocktail-party problem). NMF factors non-negative data into additive parts, like facial features.
# pros: LDA uses labels | ICA un-mixes signals | NMF parts are interpretable
# cons: Each makes strong assumptions (Gaussian classes, independence, non-negativity)
# tags: LDA, ICA, NMF, blind source separation
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_digits
from sklearn.decomposition import FastICA, NMF, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

iris = load_iris()
Zl = LinearDiscriminantAnalysis(n_components=2).fit_transform(iris.data, iris.target)
Zp = PCA(2).fit_transform(iris.data)

t = np.linspace(0, 8, 1500)
S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), (t % 2) - 1]
M = np.array([[1, 1, 1], [0.5, 2, 1], [1.5, 1, 2]])
Xmix = S @ M.T
Sica = FastICA(3, random_state=0).fit_transform(Xmix)

D = load_digits().data[:400]
nmf = NMF(8, init="nndsvda", random_state=0, max_iter=150).fit(D)

fig = plt.figure(figsize=(15, 6.4))
a = fig.add_subplot(2, 4, 1)
a.scatter(*Zp.T, c=iris.target, cmap="Set1", s=14)
a.set_title("PCA on iris")
a = fig.add_subplot(2, 4, 2)
a.scatter(*Zl.T, c=iris.target, cmap="Set1", s=14)
a.set_title("LDA on iris (uses labels)")
for i, (arr, name) in enumerate(
    [(S, "true sources"), (Xmix, "mixed signals"), (Sica, "ICA recovered")]
):
    a = fig.add_subplot(2, 4, 3 + i if i < 2 else 5)
    for j in range(3):
        a.plot(arr[:400, j] / np.abs(arr[:400, j]).max() + 2.5 * j, lw=1.2)
    a.set_title(name)
    a.set_yticks([])
for k in range(8):
    a = fig.add_subplot(4, 8, 25 + k)
    a.imshow(nmf.components_[k].reshape(8, 8), cmap="gray_r")
    a.axis("off")
fig.text(0.52, 0.27, "NMF parts (digits are sums of these strokes)", fontsize=11)
plt.tight_layout()
plt.show()
