# title: Vector Compression: Product Quantization (PQ)
# family: Vector databases
# level: Advanced
# summary: Compress 512-dim embedding vectors into 8-64 byte codes while enabling blazing-fast distance table lookups.
# idea: Product Quantization splits a high-dimensional vector space R^D into M independent low-dimensional subspaces R^(D/M). For each subspace, K-Means learns K centroids (codebook). Any vector is then encoded as M integer centroid indices (1 byte each for K=256), compressing 1024-byte float vectors into just M bytes (97% compression). At query time, asymmetric distance computation pre-computes distances from query to all centroids, replacing expensive vector dot products with fast lookup additions.
# pros: 16x - 64x RAM reduction | Extremely fast SIMD table-lookup distance computations | Scales to billions of vectors (FAISS)
# cons: Lossy approximation: introduces quantization error in distance estimates
# complexity: Query distance: O(M x K + N x M additions)
# tags: Product Quantization, PQ, vector database, FAISS, compression, embeddings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Generate high-dimensional vector dataset (N=3000 vectors, D=32 dimensions)
rng = np.random.default_rng(42)
N = 3000
D = 32
M = 4              # number of subspaces (each subspace d_sub = D/M = 8 dims)
d_sub = D // M
K = 16             # centroids per subspace (4 bits per subspace -> 16 centroids)

# Synthetic embeddings with correlated clusters
centers = rng.normal(0, 2, (10, D))
X = np.vstack([rng.normal(c, 0.5, (N // 10, D)) for c in centers])
query = X[0] + rng.normal(0, 0.2, D)  # sample query near first vector

# 1. Product Quantization Training: train K-means on each subspace
codebooks = []  # list of M codebooks, each shape (K, d_sub)
for m in range(M):
    subspace_data = X[:, m * d_sub : (m + 1) * d_sub]
    km = KMeans(n_clusters=K, n_init=1, random_state=42).fit(subspace_data)
    codebooks.append(km.cluster_centers_)
codebooks = np.array(codebooks)  # shape (M, K, d_sub)

# 2. Vector Encoding: map each vector in X to M integer codes (0..K-1)
codes = np.zeros((N, M), dtype=np.uint8)
for m in range(M):
    subspace_data = X[:, m * d_sub : (m + 1) * d_sub]
    # compute squared distance to all K centroids in subspace m
    dists = np.sum((subspace_data[:, None, :] - codebooks[m][None, :, :]) ** 2, axis=2)
    codes[:, m] = np.argmin(dists, axis=1)

raw_bytes = X.nbytes
compressed_bytes = codes.nbytes + codebooks.nbytes
print(f"Dataset Size: {N} vectors, {D} dimensions (float64)")
print(f"  Raw memory usage       : {raw_bytes / 1024:.1f} KB")
print(f"  PQ Compressed code size: {compressed_bytes / 1024:.1f} KB")
print(f"  Compression Ratio      : {raw_bytes / compressed_bytes:.1f}x compression!")

# 3. Asymmetric Distance Computation (ADC)
# Precompute query distance table to all (M x K) centroids
lut = np.zeros((M, K))
for m in range(M):
    q_sub = query[m * d_sub : (m + 1) * d_sub]
    lut[m] = np.sum((codebooks[m] - q_sub) ** 2, axis=1)

# Asymmetric distance for all N vectors by sum of table lookups (NO float multiplications!)
pq_dists = np.zeros(N)
for m in range(M):
    pq_dists += lut[m, codes[:, m]]

# Exact Euclidean distance computation
exact_dists = np.sum((X - query) ** 2, axis=1)

# Evaluation: Recall@10
top_k = 10
exact_topk = np.argsort(exact_dists)[:top_k]
pq_topk = np.argsort(pq_dists)[:top_k]
recall_10 = len(set(exact_topk) & set(pq_topk)) / float(top_k)

print(f"\nAsymmetric Distance Search Results (Top-{top_k}):")
print(f"  Exact nearest IDs : {exact_topk.tolist()}")
print(f"  PQ approx IDs     : {pq_topk.tolist()}")
print(f"  Recall@{top_k}          : {recall_10*100:.1f}%")

# Visualisation: Subspace splitting & lookup table concept
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Plot distance correlation
ax[0].scatter(exact_dists, pq_dists, alpha=0.3, s=12, color="#1a73e8")
ax[0].plot([exact_dists.min(), exact_dists.max()], [exact_dists.min(), exact_dists.max()],
           "r--", lw=2, label="Perfect 1:1 estimate")
ax[0].set_xlabel("Exact Squared Euclidean Distance")
ax[0].set_ylabel("PQ Table-Lookup Approx Distance")
ax[0].set_title(f"Distance Preserving Correlation (Recall@10 = {recall_10*100:.0f}%)")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

# Subspace Codebook Lookups (Heatmap of the query LUT)
im = ax[1].imshow(lut, aspect="auto", cmap="viridis")
ax[1].set_xlabel("Centroid Index (0..15)")
ax[1].set_ylabel("Subspace Index (0..3)")
ax[1].set_yticks(range(M))
ax[1].set_yticklabels([f"Subspace {m+1}\n(Dims {m*d_sub}-{(m+1)*d_sub-1})" for m in range(M)])
ax[1].set_title("Pre-computed Query Lookup Table (LUT)")
plt.colorbar(im, ax=ax[1], label="Squared Distance")

plt.tight_layout()
plt.show()
