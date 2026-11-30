# title: Class Imbalance: Resampling, Weights & Thresholds
# family: Model evaluation
# level: Intermediate
# summary: When 1 in 50 cases is positive, 98% accuracy is worthless. See what actually helps.
# idea: A model on imbalanced data can ignore the rare class and still score high accuracy, so use precision, recall, F1 and PR-AUC instead. Fixes: class weights (penalise rare-class errors more), oversampling the minority (SMOTE interpolates new points between neighbours), undersampling the majority, and moving the decision threshold. Resample only the training set, never the test set.
# pros: Recovers the rare class | Cheap to apply
# cons: Oversampling can overfit | Undersampling throws data away | Probabilities become miscalibrated
# tags: imbalance, SMOTE, class weights, PR curve, F1, threshold
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, recall_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

X, y = make_classification(12000, 12, n_informative=5, weights=[0.98, 0.02], class_sep=1.0, flip_y=0.01, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.4, random_state=0)
print(f"positives: {y.mean()*100:.1f}% of data | a model that always says 'negative' has accuracy {1-yte.mean():.3f}")


def smote(X, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    P, N = X[y == 1], X[y == 0]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(P)
    nbr = nn.kneighbors(P, return_distance=False)[:, 1:]
    need = len(N) - len(P)
    i = rng.integers(0, len(P), need)
    j = nbr[i, rng.integers(0, k, need)]
    new = P[i] + rng.random((need, 1)) * (P[j] - P[i])
    return np.vstack([X, new]), np.concatenate([y, np.ones(need, int)])


def undersample(X, y, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keep = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
    return X[keep], y[keep]


def lr():
    return LogisticRegression(max_iter=500)


Xs, ys = smote(Xtr, ytr)
Xu, yu = undersample(Xtr, ytr)
experiments = {
    "plain": (LogisticRegression(max_iter=500), Xtr, ytr),
    "class weights": (LogisticRegression(max_iter=500, class_weight="balanced"), Xtr, ytr),
    "SMOTE": (lr(), Xs, ys),
    "undersample": (lr(), Xu, yu),
    "RF balanced": (RandomForestClassifier(150, class_weight="balanced_subsample", min_samples_leaf=3, random_state=0, n_jobs=1), Xtr, ytr),
}
rows = {}
print(f"{'method':14s} {'acc':>6s} {'prec':>6s} {'recall':>7s} {'F1':>6s} {'PR-AUC':>7s}")
for name, (m, Xf, yf) in experiments.items():
    m.fit(Xf, yf)
    pr = m.predict_proba(Xte)[:, 1]
    pred = (pr > 0.5).astype(int)
    rows[name] = dict(acc=(pred == yte).mean(), prec=precision_score(yte, pred, zero_division=0), rec=recall_score(yte, pred),
                      f1=f1_score(yte, pred), ap=average_precision_score(yte, pr), pr=pr)
    r = rows[name]
    print(f"{name:14s} {r['acc']:6.3f} {r['prec']:6.3f} {r['rec']:7.3f} {r['f1']:6.3f} {r['ap']:7.3f}")

# threshold tuning on the plain model
pr = rows["plain"]["pr"]
ths = np.linspace(0.02, 0.6, 60)
f1s = [f1_score(yte, pr > t) for t in ths]
best = ths[int(np.argmax(f1s))]
print(f"plain model: F1 at threshold 0.5 = {rows['plain']['f1']:.3f}; best threshold {best:.2f} gives F1 = {max(f1s):.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
names = list(rows)
w = 0.27
ax[0].bar(np.arange(len(names)) - w, [rows[n]["acc"] for n in names], w, label="accuracy", color="C7")
ax[0].bar(np.arange(len(names)), [rows[n]["rec"] for n in names], w, label="recall", color="C0")
ax[0].bar(np.arange(len(names)) + w, [rows[n]["f1"] for n in names], w, label="F1", color="C2")
ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels(names, rotation=30, fontsize=8)
ax[0].set_title("Accuracy hides what recall and F1 reveal")
ax[0].legend(fontsize=8)
for n in ["plain", "class weights", "RF balanced"]:
    p, r_, _ = precision_recall_curve(yte, rows[n]["pr"])
    ax[1].plot(r_, p, label=f"{n} (AP {rows[n]['ap']:.2f})")
ax[1].set(title="Precision-recall curves", xlabel="recall", ylabel="precision")
ax[1].legend(fontsize=8)
ax[2].plot(ths, f1s)
ax[2].axvline(best, color="C3", ls="--")
ax[2].set(title="Moving the threshold (plain model)", xlabel="decision threshold", ylabel="F1")
plt.show()
