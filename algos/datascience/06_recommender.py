# title: Recommender Systems: Collaborative Filtering & Matrix Factorisation
# family: Recommenders
# level: Intermediate
# summary: Predict what a user will like from the ratings of similar users, or from learned latent tastes.
# idea: User-based collaborative filtering recommends items liked by users with similar rating vectors (cosine similarity). Matrix factorisation learns a low-dimensional taste vector per user and attribute vector per item so that their dot product reproduces known ratings, then fills in the missing ones.
# pros: No item content needed | Matrix factorisation scales and generalises
# cons: Cold-start problem | Sparse data | Popularity bias
# tags: collaborative filtering, cosine similarity, SGD, latent factors
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
U, I, K = 60, 40, 3
Pt, Qt = rng.normal(0, 1, (U, K)), rng.normal(0, 1, (I, K))
full = np.clip(3 + Pt @ Qt.T * 0.8 + rng.normal(0, 0.3, (U, I)), 1, 5)
mask = rng.random((U, I)) < 0.25
train_mask = mask & (rng.random((U, I)) < 0.8)
test_mask = mask & ~train_mask
R = np.where(train_mask, full, np.nan)

# --- user-based CF
Rf = np.where(train_mask, full - np.nanmean(R, 1, keepdims=True), 0)
norm = np.linalg.norm(Rf, axis=1, keepdims=True) + 1e-9
S = (Rf / norm) @ (Rf / norm).T
np.fill_diagonal(S, 0)
pred_cf = np.nanmean(R, 1, keepdims=True) + (S @ Rf) / (np.abs(S) @ train_mask.astype(float) + 1e-9)
# --- matrix factorisation with SGD
P = rng.normal(0, 0.1, (U, K))
Q = rng.normal(0, 0.1, (I, K))
mu = np.nanmean(R)
rmse_hist = []
us, is_ = np.nonzero(train_mask)
for epoch in range(80):
    for k in rng.permutation(len(us)):
        u, i = us[k], is_[k]
        e = full[u, i] - (mu + P[u] @ Q[i])
        pu = P[u].copy()
        P[u] += 0.02 * (e * Q[i] - 0.3 * P[u])
        Q[i] += 0.02 * (e * pu - 0.3 * Q[i])
    pm = np.clip(mu + P @ Q.T, 1, 5)
    rmse_hist.append(np.sqrt(((pm - full)[test_mask] ** 2).mean()))
rmse = lambda p: np.sqrt(((np.clip(p, 1, 5) - full)[test_mask] ** 2).mean())
print(
    f"test RMSE | global mean {rmse(np.full_like(full, mu)):.3f} | user-based CF {rmse(pred_cf):.3f} | matrix factorisation {rmse_hist[-1]:.3f}"
)

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].imshow(np.where(train_mask, full, np.nan), cmap="YlGnBu", aspect="auto")
ax[0].set(title="Observed ratings (blank = unknown)", xlabel="item", ylabel="user")
ax[0].grid(False)
ax[1].imshow(np.clip(mu + P @ Q.T, 1, 5), cmap="YlGnBu", aspect="auto")
ax[1].set(title="Matrix factorisation fills everything")
ax[1].grid(False)
ax[2].plot(rmse_hist)
ax[2].axhline(rmse(pred_cf), color="#ea4335", ls="--", label="user-based CF")
ax[2].legend()
ax[2].set(title="Test RMSE per epoch", xlabel="epoch")
ax[3].scatter(*P[:, :2].T, s=18)
ax[3].set_title("User taste vectors (first 2 dims)")
plt.tight_layout()
plt.show()
