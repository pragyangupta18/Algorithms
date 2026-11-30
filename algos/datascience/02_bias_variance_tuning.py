# title: Bias-Variance, Learning Curves & Hyper-parameter Search
# family: Evaluation
# level: Intermediate
# summary: Diagnose under- and over-fitting, then tune a model with grid search.
# idea: Learning curves plot train and validation score against training size: a big gap means high variance (get more data or regularise), two low converged curves mean high bias (use a richer model). Validation curves sweep one hyper-parameter; grid search tries combinations with cross-validation.
# pros: Tells you what to fix next
# cons: Grid search is expensive | Beware tuning on the test set
# tags: learning curve, validation curve, grid search, overfitting
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import learning_curve, validation_curve, GridSearchCV

X, y = load_digits(return_X_y=True)
X, y = X[:500], y[:500]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, (name, m) in zip(
    ax[:2], [("Naive Bayes (high bias)", GaussianNB()), ("RBF-SVM (better fit)", SVC(gamma=0.001))]
):
    sz, tr, va = learning_curve(m, X, y, cv=3, train_sizes=np.linspace(0.2, 1, 4), random_state=0)
    a.plot(sz, tr.mean(1), "o-", label="train")
    a.plot(sz, va.mean(1), "o-", label="validation")
    a.fill_between(sz, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.15)
    a.set(title=name, xlabel="training examples", ylim=(0.7, 1.02))
    a.legend()
g = np.logspace(-4, -1, 5)
tr, va = validation_curve(SVC(), X, y, param_name="gamma", param_range=g, cv=3)
ax[2].semilogx(g, tr.mean(1), "o-", label="train")
ax[2].semilogx(g, va.mean(1), "o-", label="validation")
ax[2].set(title="Validation curve: SVM gamma", xlabel="gamma")
ax[2].legend()
gs = GridSearchCV(SVC(), {"C": [0.1, 1, 10, 100], "gamma": [1e-4, 1e-3, 1e-2]}, cv=3).fit(X, y)
S = gs.cv_results_["mean_test_score"].reshape(4, 3)
im = ax[3].imshow(S, cmap="viridis")
ax[3].grid(False)
ax[3].set(
    xticks=range(3),
    xticklabels=["1e-4", "1e-3", "1e-2"],
    yticks=range(4),
    yticklabels=[0.1, 1, 10, 100],
    xlabel="gamma",
    ylabel="C",
    title="Grid search CV accuracy",
)
for i in range(4):
    for j in range(3):
        ax[3].text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
print("best params:", gs.best_params_, f"CV accuracy {gs.best_score_:.3f}")
plt.tight_layout()
plt.show()
