# title: Vector Indexing: HNSW (Hierarchical Navigable Small World)
# family: Vector databases
# level: Advanced
# summary: Ultra-fast approximate nearest neighbour search across millions of embeddings using multi-layer skip graphs.
# idea: HNSW constructs a multi-layer graph hierarchy inspired by skip lists. Top layers contain sparse long-range highway links for rapid routing across the dataset; bottom layers contain dense local connections for fine-grained nearest neighbour refinement. Searching starts at the top layer with greedy routing and descends down to layer 0, achieving logarithmic search time O(log N) with near 100% recall.
# pros: Industry standard for vector search (Pinecone, Weaviate, Qdrant, Milvus) | Sub-millisecond queries | High recall (>98%)
# cons: Higher RAM usage than inverted files (IVF) | Non-trivial index construction time
# complexity: Search: O(log N) vs Exact Brute-Force O(N)
# tags: HNSW, vector search, ANN, embeddings, skip graph, vector database
import numpy as np
import matplotlib.pyplot as plt

# Generate 2D vector dataset with distinct clusters for clear visualization
rng = np.random.default_rng(42)
N = 100
dim = 2
centers = np.array([[-3, -3], [-3, 3], [3, -3], [3, 3], [0, 0]]) * 1.5
X = np.vstack([rng.normal(c, 0.8, (N // len(centers), dim)) for c in centers])
N = len(X)

# Build a 3-layer HNSW graph index (L2 highway, L1 medium, L0 all nodes)
max_layers = 3
M_links = 6  # max connections per node per layer

# Level assignment: layer 0 has all nodes; layer 1 has ~30%; layer 2 has ~10%
node_layers = np.zeros(N, dtype=int)
for i in range(N):
    if rng.random() < 0.12:
        node_layers[i] = 2
    elif rng.random() < 0.35:
        node_layers[i] = 1
# Ensure entry point exists at top layer
node_layers[0] = 2

# Build layer adjacency lists (connecting to nearest neighbors in each layer)
layer_adj = [{} for _ in range(max_layers)]
for l in range(max_layers):
    nodes_in_layer = np.where(node_layers >= l)[0]
    for u in nodes_in_layer:
        other_nodes = [v for v in nodes_in_layer if v != u]
        if other_nodes:
            dists = np.linalg.norm(X[other_nodes] - X[u], axis=1)
            nearest = [other_nodes[idx] for idx in np.argsort(dists)[:M_links]]
            layer_adj[l][u] = nearest
        else:
            layer_adj[l][u] = []

entry_point = 0


# HNSW Search: Greedy multi-layer navigation with beam search at layer 0
def hnsw_search(query_vec, k_neighbors=5, ef_search=16):
    cur_node = entry_point
    visited_path = []

    # 1. Greedy routing on top highway layers
    for l in reversed(range(1, max_layers)):
        visited_layer = [cur_node]
        improved = True
        while improved:
            improved = False
            cur_dist = np.linalg.norm(X[cur_node] - query_vec)
            for nbr in layer_adj[l].get(cur_node, []):
                visited_layer.append(nbr)
                d = np.linalg.norm(X[nbr] - query_vec)
                if d < cur_dist:
                    cur_dist = d
                    cur_node = nbr
                    improved = True
        visited_path.append((l, visited_layer))

    # 2. Priority-queue exploration on bottom dense layer (Layer 0)
    visited_l0 = set([cur_node])
    candidates = [(np.linalg.norm(X[cur_node] - query_vec), cur_node)]
    results_found = [(np.linalg.norm(X[cur_node] - query_vec), cur_node)]

    while candidates:
        candidates.sort(key=lambda x: x[0])
        closest_dist, closest_node = candidates.pop(0)

        # if closest candidate is further than furthest result in bounded size ef_search
        results_found.sort(key=lambda x: x[0])
        if len(results_found) >= ef_search and closest_dist > results_found[-1][0]:
            break

        for nbr in layer_adj[0].get(closest_node, []):
            if nbr not in visited_l0:
                visited_l0.add(nbr)
                d_nbr = np.linalg.norm(X[nbr] - query_vec)
                if len(results_found) < ef_search or d_nbr < results_found[-1][0]:
                    candidates.append((d_nbr, nbr))
                    results_found.append((d_nbr, nbr))
                    results_found.sort(key=lambda x: x[0])
                    if len(results_found) > ef_search:
                        results_found.pop(-1)

    visited_path.append((0, list(visited_l0)))
    top_k_indices = [idx for _, idx in results_found[:k_neighbors]]
    return top_k_indices, visited_path, len(visited_l0)


# Run query
query = np.array([3.2, 3.0])
hnsw_res, path, hops = hnsw_search(query, k_neighbors=5, ef_search=16)

# Exact brute-force ground truth
exact_dists = np.linalg.norm(X - query, axis=1)
exact_top5 = np.argsort(exact_dists)[:5]
recall = len(set(hnsw_res) & set(exact_top5)) / 5.0

print(f"HNSW Search for query {query}:")
print(f"  Exact top-5 indices: {exact_top5.tolist()}")
print(f"  HNSW found indices : {hnsw_res}")
print(f"  Recall@5: {recall*100:.0f}% (scanned only {hops}/{N} nodes = {hops/N*100:.1f}% of data)")

# Visualisation: 3 layers of HNSW
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
layer_titles = ["Layer 2 (Highway Routing)", "Layer 1 (Medium Scale)", "Layer 0 (Full Dense Graph)"]

for l in range(max_layers):
    nodes_l = np.where(node_layers >= l)[0]

    # Draw layer edges
    for u in nodes_l:
        for v in layer_adj[l].get(u, []):
            if u < v:
                ax[max_layers - 1 - l].plot([X[u, 0], X[v, 0]], [X[u, 1], X[v, 1]],
                                            color="#cccccc", lw=1.2, zorder=1)

    # Draw nodes in this layer
    ax[max_layers - 1 - l].scatter(X[nodes_l, 0], X[nodes_l, 1], s=80,
                                   color="#1a73e8" if l == 0 else ("#fbbc04" if l == 1 else "#ea4335"),
                                   edgecolors="black", zorder=2)

    # Highlight search path on that layer
    layer_visits = [p[1] for p in path if p[0] == l]
    if layer_visits:
        v_nodes = layer_visits[0]
        for step in range(len(v_nodes) - 1):
            u, v = v_nodes[step], v_nodes[step + 1]
            ax[max_layers - 1 - l].annotate("", xy=X[v], xytext=X[u],
                                            arrowprops=dict(arrowstyle="-|>", color="#d93025", lw=2, mutation_scale=12))

    # Plot query
    ax[max_layers - 1 - l].scatter(query[0], query[1], s=180, color="#d93025", marker="*", zorder=4, label="Query")
    ax[max_layers - 1 - l].set_title(f"{layer_titles[max_layers - 1 - l]}\n({len(nodes_l)} nodes)")
    ax[max_layers - 1 - l].grid(True, alpha=0.3)
    ax[max_layers - 1 - l].set_xlim(-6.5, 6.5)
    ax[max_layers - 1 - l].set_ylim(-6.5, 6.5)

plt.tight_layout()
plt.show()
