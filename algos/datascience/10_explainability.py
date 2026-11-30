# title: Explainability: Permutation Importance, PDP & SHAP
# family: Interpretability
# level: Advanced
# summary: Open the black box: which features matter, how the prediction changes with them, and why one prediction was made.
# idea: Permutation importance shuffles one feature and measures how much the score drops. A partial dependence plot (PDP) averages predictions while sweeping one feature. SHAP gives each feature a fair share of one prediction using Shapley values from game theory: average its marginal contribution over all orders of adding features. Contributions add up exactly to (prediction − average prediction).
# pros: Works on any model | SHAP is additive and consistent | Builds trust and finds bugs
# cons: Correlated features blur importance | Exact SHAP is exponential | Explains the model, not causality
# complexity: Exact Shapley: O(2^d); permutation importance: O(d x predictions)
# tags: SHAP, permutation importance, PDP, interpretability, feature importance
import itertools
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 2000
names = ["income", "age", "debt", "noise1", "noise2"]
X = np.column_stack([rng.normal(50, 15, n), rng.uniform(20, 70, n), rng.uniform(0, 40, n), rng.normal(size=n), rng.normal(size=n)])
y = 0.8 * X[:, 0] - 1.2 * X[:, 2] + 0.02 * (X[:, 1] - 45) ** 2 + 0.02 * X[:, 0] * X[:, 2] / 10 + rng.normal(0, 2, n)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
model = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(Xtr, ytr)
print(f"model R² on test data: {model.score(Xte, yte):.3f}")

# 1. permutation importance
base = model.score(Xte, yte)
imp = []
for j in range(5):
    drops = []
    for _ in range(5):
        Xp = Xte.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        drops.append(base - model.score(Xp, yte))
    imp.append(np.mean(drops))
print("permutation importance:", {k: round(v, 3) for k, v in zip(names, imp)})

# 2. partial dependence
def pdp(j, grid):
    out = []
    for v in grid:
        Xp = Xte.copy()
        Xp[:, j] = v
        out.append(model.predict(Xp).mean())
    return np.array(out)


# 3. exact Shapley values for one prediction (background = training mean-sample)
bg = Xtr[rng.choice(len(Xtr), 100, replace=False)]


def value(x, S):
    Z = bg.copy()
    if S:
        Z[:, list(S)] = x[list(S)]
    return model.predict(Z).mean()


def shapley(x):
    d = len(x)
    phi = np.zeros(d)
    cache = {}
    v = lambda S: cache.setdefault(tuple(sorted(S)), value(x, S))
    from math import factorial

    for j in range(d):
        others = [k for k in range(d) if k != j]
        for r in range(d):
            for S in itertools.combinations(others, r):
                wgt = factorial(r) * factorial(d - r - 1) / factorial(d)
                phi[j] += wgt * (v(S + (j,)) - v(S))
    return phi


x0 = np.array([80.0, 30.0, 35.0, 0.0, 0.0])
phi = shapley(x0)
pred = model.predict(x0[None])[0]
avg = model.predict(bg).mean()
print(f"prediction {pred:.2f} = average {avg:.2f} + contributions {phi.sum():.2f}  (additivity gap {abs(pred-avg-phi.sum()):.4f})")
print("SHAP contributions:", {k: round(v, 2) for k, v in zip(names, phi)})

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
order = np.argsort(imp)
ax[0].barh([names[i] for i in order], np.array(imp)[order], color="C0")
ax[0].set(title="Permutation importance (R² drop)")
for j, c in [(0, "C0"), (2, "C3"), (1, "C2")]:
    g = np.linspace(X[:, j].min(), X[:, j].max(), 30)
    p = pdp(j, g)
    ax[1].plot((g - g.min()) / (g.max() - g.min()), p, c, label=names[j])
ax[1].set(title="Partial dependence (x scaled 0-1)", xlabel="feature value (scaled)", ylabel="avg prediction")
ax[1].legend()
colors = ["C2" if v > 0 else "C3" for v in phi]
ax[2].barh(names[::-1], phi[::-1], color=colors[::-1])
ax[2].axvline(0, color="k", lw=1)
ax[2].set(title=f"Why this prediction? (avg {avg:.0f} -> {pred:.0f})", xlabel="SHAP contribution")
plt.show()
