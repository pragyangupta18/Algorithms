# title: Model Evaluation: Metrics, ROC & Cross-Validation
# family: Evaluation
# level: Beginner
# summary: Accuracy lies on imbalanced data. See confusion matrices, precision/recall, ROC and PR curves.
# idea: A confusion matrix counts TP/FP/FN/TN. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 balances them. ROC plots TPR vs FPR across thresholds (AUC = ranking quality); precision-recall curves are more honest when positives are rare. Cross-validation estimates how the score varies across data splits.
# pros: Essential for trustworthy models
# cons: Metric choice must match the business cost
# tags: ROC, AUC, precision, recall, F1, cross-validation
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
    accuracy_score,
    roc_auc_score,
)

X, y = make_classification(4000, 12, n_informative=5, weights=[0.95], flip_y=0.02, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=0)
models = {
    "Logistic": LogisticRegression(max_iter=500),
    "Forest": RandomForestClassifier(150, random_state=0),
}
for m in models.values():
    m.fit(Xtr, ytr)
print(
    f"always predicting 'negative' gives accuracy {(yte == 0).mean():.3f}  (looks great, catches nothing!)\n"
)
print(classification_report(yte, models["Forest"].predict(Xte), digits=3))
for n, m in models.items():
    print(
        f"{n:9s} accuracy {accuracy_score(yte, m.predict(Xte)):.3f}  AUC {roc_auc_score(yte, m.predict_proba(Xte)[:, 1]):.3f}  CV-AUC {cross_val_score(m, X, y, cv=5, scoring='roc_auc').mean():.3f}"
    )

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ConfusionMatrixDisplay.from_estimator(
    models["Forest"], Xte, yte, ax=ax[0], colorbar=False, cmap="Blues"
)
ax[0].set_title("Confusion matrix (Forest)")
ax[0].grid(False)
for n, m in models.items():
    RocCurveDisplay.from_estimator(m, Xte, yte, ax=ax[1], name=n)
    PrecisionRecallDisplay.from_estimator(m, Xte, yte, ax=ax[2], name=n)
ax[1].plot([0, 1], [0, 1], "k--", lw=1)
ax[1].set_title("ROC curve")
ax[2].set_title("Precision-Recall curve")
p = models["Forest"].predict_proba(Xte)[:, 1]
ts = np.linspace(0.02, 0.98, 50)
from sklearn.metrics import precision_score, recall_score, f1_score

ax[3].plot(ts, [precision_score(yte, p > t, zero_division=0) for t in ts], label="precision")
ax[3].plot(ts, [recall_score(yte, p > t) for t in ts], label="recall")
ax[3].plot(ts, [f1_score(yte, p > t) for t in ts], label="F1", lw=2)
ax[3].legend()
ax[3].set(title="Threshold trade-off", xlabel="decision threshold")
plt.tight_layout()
plt.show()
