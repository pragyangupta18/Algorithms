# title: Classifier Showdown
# family: Comparison
# level: Beginner
# summary: Eight classifiers, three datasets, one picture. See how boundary shapes differ.
# idea: Every algorithm has an inductive bias. Linear models draw lines, trees draw boxes, KNN and RBF-SVM draw blobs, forests average many boxes. No single model wins everywhere, so the dataset decides.
# pros: Builds intuition for model choice
# cons: 2-D toy data does not reflect high-dimensional behaviour
# tags: comparison, decision boundary
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

models = {
    "Logistic": LogisticRegression(),
    "KNN (5)": KNeighborsClassifier(5),
    "SVM (RBF)": SVC(gamma=2),
    "Tree": DecisionTreeClassifier(max_depth=5),
    "Forest": RandomForestClassifier(50, max_depth=5, random_state=0),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=0),
    "Naive Bayes": GaussianNB(),
}
rng = np.random.RandomState(2)
lin = make_classification(
    n_features=2, n_redundant=0, n_informative=2, random_state=1, n_clusters_per_class=1
)
lin = (lin[0] + 2 * rng.uniform(size=lin[0].shape), lin[1])
sets = [
    make_moons(noise=0.3, random_state=0),
    make_circles(noise=0.2, factor=0.5, random_state=1),
    lin,
]

fig, axes = plt.subplots(3, len(models) + 1, figsize=(2.2 * (len(models) + 1), 6.6))
for r, (X, y) in enumerate(sets):
    X = StandardScaler().fit_transform(X)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 150), np.linspace(-2.5, 2.5, 150))
    axes[r, 0].scatter(*X.T, c=y, cmap="coolwarm", s=14)
    axes[r, 0].set(xticks=[], yticks=[])
    if r == 0:
        axes[r, 0].set_title("data", fontsize=9)
    for c, (name, m) in enumerate(models.items(), 1):
        m.fit(X, y)
        Z = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        axes[r, c].contourf(gx, gy, Z, cmap="coolwarm", alpha=0.45)
        axes[r, c].scatter(*X.T, c=y, cmap="coolwarm", s=10, edgecolor="w", linewidth=0.3)
        axes[r, c].set(xticks=[], yticks=[])
        axes[r, c].text(2.4, -2.4, f"{m.score(X, y):.2f}", ha="right", fontsize=9)
        if r == 0:
            axes[r, c].set_title(name, fontsize=9)
plt.tight_layout()
plt.show()
