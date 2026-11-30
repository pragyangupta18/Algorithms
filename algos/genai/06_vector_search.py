# title: Vector Search: Exact, LSH & IVF
# family: LLM applications
# level: Intermediate
# summary: Find nearest neighbours among many embeddings fast: brute force vs hashing vs clustering-based indexes.
# idea: Vector databases store embeddings and return the closest ones to a query. Exact search compares against everything (O(n)). Approximate indexes trade a little recall for big speed-ups: random-hyperplane LSH hashes similar vectors into the same bucket; IVF clusters the vectors with k-means and only scans the few clusters nearest the query. We measure recall against the exact answer and the fraction of the data scanned.
# pros: Sub-linear query time | Powers RAG and recommendation | Tunable recall/speed
# cons: Approximate: can miss true neighbours | Index build cost | Needs good embeddings
# complexity: Exact O(n d); IVF about O((n/nlist)*nprobe*d)
# tags: ANN, LSH, IVF, FAISS, embeddings, vector database
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
n, d, nq = 6000, 32, 100
centers = rng.normal(0, 3, (40, d))
X = centers[rng.integers(0, 40, n)] + rng.normal(0, 1, (n, d))
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = X[rng.choice(n, nq, replace=False)] + rng.normal(0, 0.02, (nq, d))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
K = 10
exact = np.argsort(-(Q @ X.T), axis=1)[:, :K]


def recall(found):
    return np.mean([len(set(f) & set(e)) / K for f, e in zip(found, exact)])


# --- IVF: k-means partition, scan only nprobe clusters
nlist = 64
km = KMeans(nlist, n_init=1, random_state=0).fit(X)
cells = [np.where(km.labels_ == c)[0] for c in range(nlist)]
cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)


def ivf(nprobe):
    out, scanned = [], 0
    for q in Q:
        pick = np.argsort(-(cen @ q))[:nprobe]
        cand = np.concatenate([cells[c] for c in pick])
        scanned += len(cand)
        out.append(cand[np.argsort(-(X[cand] @ q))[:K]])
    return out, scanned / (nq * n)


# --- LSH: random hyperplanes -> bit signature -> bucket
def lsh(bits, tables):
    out, scanned = [], 0
    planes = [rng.normal(size=(d, bits)) for _ in range(tables)]
    keys = [(X @ p > 0) @ (1 << np.arange(bits)) for p in planes]
    buckets = []
    for k_ in keys:
        b = {}
        for i, key in enumerate(k_):
            b.setdefault(int(key), []).append(i)
        buckets.append(b)
    for q in Q:
        cand = set()
        for p, b in zip(planes, buckets):
            cand.update(b.get(int((q @ p > 0) @ (1 << np.arange(bits))), []))
        cand = np.array(sorted(cand)) if cand else np.arange(0)
        scanned += len(cand)
        out.append(cand[np.argsort(-(X[cand] @ q))[:K]] if len(cand) else cand)
    return out, scanned / (nq * n)


print(f"{n} vectors, dim {d}. Exact search scans 100% of the data (recall 1.00).")
ivf_pts = []
for npb in [1, 2, 4, 8, 16, 32]:
    f, s = ivf(npb)
    ivf_pts.append((s, recall(f)))
    print(f"IVF  nprobe={npb:2d}: scans {s*100:5.1f}%  recall@{K} {recall(f):.2f}")
lsh_pts = []
for bits, tables in [(10, 2), (8, 4), (8, 8), (6, 10), (6, 20)]:
    f, s = lsh(bits, tables)
    lsh_pts.append((s, recall(f)))
    print(f"LSH  bits={bits:2d} tables={tables:2d}: scans {s*100:5.1f}%  recall@{K} {recall(f):.2f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(*zip(*ivf_pts), "o-", label="IVF (vary nprobe)")
ax[0].plot(*zip(*lsh_pts), "s-", label="LSH (vary bits/tables)")
ax[0].scatter([1], [1], color="k", label="exact", zorder=3)
ax[0].set(title="Speed vs accuracy trade-off", xlabel="fraction of vectors scanned", ylabel=f"recall@{K}")
ax[0].legend()
from sklearn.decomposition import PCA

Z = PCA(2).fit_transform(X)
ax[1].scatter(*Z.T, c=km.labels_, cmap="tab20", s=4)
ax[1].set_title("IVF cells (k-means partitions, PCA view)")
plt.show()
