# title: Data & Concept Drift Detection
# family: MLOps
# level: Intermediate
# summary: Detect when live data stops looking like training data, before accuracy silently collapses.
# idea: A deployed model assumes tomorrow looks like training. Covariate drift means the input distribution shifts; concept drift means the relationship between inputs and labels changes. Detect drift by comparing a recent window to a reference: the Kolmogorov-Smirnov test and the Population Stability Index (PSI) for single features, and a domain classifier (can a model tell old from new?) for multivariate shift. When error or drift crosses a threshold, retrain.
# pros: Early warning without labels | Simple, cheap statistics
# cons: Many false alarms with many features | Covariate drift does not always hurt accuracy
# tags: drift, KS test, PSI, covariate shift, concept drift, monitoring, MLOps
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)


def make(n, shift=0.0, concept=0.0):
    X = rng.normal(0, 1, (n, 4))
    X[:, 0] += shift  # covariate drift on feature 0
    w = np.array([1.5, -1.0, 0.5, 0.0]) + concept * np.array([-3, 0, 0, 2.0])  # concept drift
    y = (X @ w + rng.normal(0, 0.5, n) > 0).astype(int)
    return X, y


def psi(a, b, bins=10):
    edges = np.quantile(a, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(b, edges)[0] / len(b) + 1e-4
    return float(((pb - pa) * np.log(pb / pa)).sum())


Xref, yref = make(3000)
clf = GradientBoostingClassifier(random_state=0).fit(Xref, yref)
print(f"reference accuracy: {clf.score(*make(2000)):.3f}")

# simulate 24 weeks: covariate drift starts at week 8, concept drift at week 16
weeks = np.arange(24)
acc, ks_p, psis = [], [], []
for w in weeks:
    shift = 0.0 if w < 8 else 0.25 * (w - 7)
    concept = 0.0 if w < 16 else 0.05 * (w - 15)
    X, y = make(800, shift, concept)
    acc.append(clf.score(X, y))
    ks_p.append(stats.ks_2samp(Xref[:, 0], X[:, 0]).pvalue)
    psis.append(psi(Xref[:, 0], X[:, 0]))
alarm_ks = next((int(w) for w in weeks if ks_p[w] < 0.001), None)
alarm_psi = next((int(w) for w in weeks if psis[w] > 0.2), None)
alarm_acc = next((int(w) for w in weeks if acc[w] < 0.9 * acc[0]), None)
print(f"true covariate drift starts week 8 | KS test alarm: week {alarm_ks} | PSI > 0.2 alarm: week {alarm_psi}")
print(f"true concept drift starts week 16  | accuracy falls below 90% of baseline: week {alarm_acc}")
print(f"accuracy: week 0 {acc[0]:.3f} -> week 7 {acc[7]:.3f} -> week 15 {acc[15]:.3f} -> week 23 {acc[-1]:.3f}")

# domain classifier: can a model tell reference from live data?
Xlive, _ = make(1000, shift=1.0)
Xd = np.vstack([Xref[:1000], Xlive])
yd = np.r_[np.zeros(1000), np.ones(1000)]
auc_no = cross_val_score(RandomForestClassifier(80, random_state=0, n_jobs=1), np.vstack([Xref[:1000], make(1000)[0]]), yd, cv=3, scoring="roc_auc").mean()
auc_dr = cross_val_score(RandomForestClassifier(80, random_state=0, n_jobs=1), Xd, yd, cv=3, scoring="roc_auc").mean()
print(f"domain classifier AUC: no drift {auc_no:.2f} (0.5 = indistinguishable) | with drift {auc_dr:.2f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(weeks, acc, "o-")
ax[0].axvline(8, color="C1", ls="--", label="covariate drift")
ax[0].axvline(16, color="C3", ls="--", label="concept drift")
ax[0].set(title="Concept drift hurts accuracy; covariate drift may not", xlabel="week", ylabel="accuracy")
ax[0].legend()
ax[1].plot(weeks, psis, "o-", color="C4")
ax[1].axhline(0.2, color="k", ls="--", lw=1)
ax[1].set(title="PSI of feature 0 (alarm > 0.2)", xlabel="week")
ax[2].hist(Xref[:, 0], 40, alpha=0.5, density=True, label="reference")
ax[2].hist(make(800, 1.75)[0][:, 0], 40, alpha=0.5, density=True, label="live (week 14)")
ax[2].set(title="Feature 0 distribution moved")
ax[2].legend()
plt.show()
