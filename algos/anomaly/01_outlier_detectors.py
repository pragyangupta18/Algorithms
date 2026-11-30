# title: Isolation Forest & Local Outlier Factor
# family: Outlier detection
# level: Intermediate
# summary: Two complementary ways to flag strange points: isolate them, or compare local density.
# idea: Isolation Forest builds random trees; anomalies are separated from the rest in very few splits (short path length). LOF compares a point's local density to its neighbours', so a point in a sparse patch surrounded by dense points scores high.
# pros: Isolation Forest scales well | LOF handles varying density
# cons: Contamination must be guessed | LOF is slow on big data
# tags: outliers, path length, density
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM

rng = np.random.default_rng(0)
X = np.r_[
    rng.normal(0, 0.6, (200, 2)) + [2, 2],
    rng.normal(0, 1.2, (200, 2)) - [2, 2],
    rng.uniform(-6, 6, (25, 2)),
]
gx, gy = np.meshgrid(np.linspace(-7, 7, 200), np.linspace(-7, 7, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
models = {
    "Isolation Forest": IsolationForest(contamination=0.1, random_state=0),
    "LOF": LocalOutlierFactor(n_neighbors=25, contamination=0.1, novelty=True),
    "One-Class SVM": OneClassSVM(nu=0.1, gamma=0.2),
    "Elliptic Envelope": EllipticEnvelope(contamination=0.1, random_state=0),
}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, (n, m) in zip(ax, models.items()):
    m.fit(X)
    pred = m.predict(X)
    Z = m.decision_function(grid).reshape(gx.shape)
    a.contourf(gx, gy, Z, 15, cmap="Blues", alpha=0.6)
    a.contour(gx, gy, Z, [0], colors="k")
    a.scatter(*X[pred == 1].T, s=8, color="#5f6368")
    a.scatter(*X[pred == -1].T, s=22, color="#ea4335")
    a.set_title(f"{n}: {(pred == -1).sum()} flagged")
plt.show()
