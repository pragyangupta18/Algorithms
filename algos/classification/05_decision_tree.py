# title: Decision Tree
# family: Tree-based
# level: Beginner
# summary: A flowchart of yes/no questions learned from data.
# idea: At every node the tree picks the feature and threshold that best separate the classes (lowest Gini impurity or entropy), then recurses. Depth controls complexity: deep trees memorise the training set.
# pros: Human-readable | No scaling needed | Handles mixed data
# cons: Overfits easily | Unstable to small data changes | Axis-aligned splits only
# complexity: O(n·d·log n)
# tags: gini, entropy, interpretable
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import cross_val_score

iris = load_iris()
X, y = iris.data[:, 2:], iris.target
clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)

fig = plt.figure(figsize=(12, 4.6))
ax1 = fig.add_subplot(1, 2, 1)
plot_tree(
    clf,
    feature_names=["petal length", "petal width"],
    class_names=list(iris.target_names),
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax1,
)
ax2 = fig.add_subplot(1, 2, 2)
gx, gy = np.meshgrid(np.linspace(0.5, 7.5, 300), np.linspace(0, 3, 300))
ax2.contourf(
    gx, gy, clf.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), cmap="Set2", alpha=0.6
)
ax2.scatter(*X.T, c=y, cmap="Set2", edgecolor="k", s=30)
ax2.set(title="Rectangular decision regions", xlabel="petal length", ylabel="petal width")
plt.show()

for d in (1, 2, 3, 5, 10):
    s = cross_val_score(
        DecisionTreeClassifier(max_depth=d, random_state=0), iris.data, y, cv=5
    ).mean()
    print(f"max_depth={d:2d}  CV accuracy={s:.3f}")
