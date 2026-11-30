# title: Knowledge Graph Embeddings: TransE
# family: Knowledge representation
# level: Advanced
# summary: Learn entity and relation vectors such that head + relation ≈ tail, enabling link prediction and fact completion.
# idea: TransE embeds knowledge graph entities (head h, tail t) and relations (r) in the same continuous vector space. If a factual triple (h, r, t) holds, the relation operates as a geometric translation: h + r ≈ t. Training uses a margin-based ranking loss L = max(0, γ + d(h+r, t) - d(h'+r, t')) where (h', r, t') is a corrupted negative triple created by replacing head or tail with a random entity.
# pros: Extremely simple and fast | Parameter efficient: only O(|E|·d + |R|·d) | Generalises well on 1-to-1 relationships
# cons: Struggles with 1-to-many, many-to-1, and reflexive relations (which TransH/RotatE address)
# complexity: O(triples x dim) per epoch
# tags: knowledge graph, TransE, link prediction, entity embeddings, relations, KG
import numpy as np
import matplotlib.pyplot as plt

# A curated mini Knowledge Graph (entities & relations)
entities = [
    "Python", "Guido_van_Rossum", "PyTorch", "NumPy", "TensorFlow",
    "Linear_Algebra", "Deep_Learning", "Machine_Learning", "Meta", "Google"
]
relations = [
    "created_by", "depends_on", "subfield_of", "developed_by"
]

E = {name: i for i, name in enumerate(entities)}
R = {name: i for i, name in enumerate(relations)}
num_entities = len(entities)
num_relations = len(relations)

# Ground-truth factual triples (h, r, t)
triples = [
    (E["Python"], R["created_by"], E["Guido_van_Rossum"]),
    (E["PyTorch"], R["depends_on"], E["Python"]),
    (E["PyTorch"], R["depends_on"], E["NumPy"]),
    (E["TensorFlow"], R["depends_on"], E["Python"]),
    (E["TensorFlow"], R["depends_on"], E["NumPy"]),
    (E["PyTorch"], R["developed_by"], E["Meta"]),
    (E["TensorFlow"], R["developed_by"], E["Google"]),
    (E["Deep_Learning"], R["subfield_of"], E["Machine_Learning"]),
    (E["Machine_Learning"], R["depends_on"], E["Linear_Algebra"]),
    (E["Deep_Learning"], R["depends_on"], E["Linear_Algebra"]),
]
triples = np.array(triples)

# Initialize embeddings
rng = np.random.default_rng(42)
dim = 8
margin = 1.0
lr = 0.02

# Entity and relation embeddings
ent_emb = rng.uniform(-6.0 / np.sqrt(dim), 6.0 / np.sqrt(dim), (num_entities, dim))
ent_emb /= np.linalg.norm(ent_emb, axis=1, keepdims=True)  # normalize entity vectors
rel_emb = rng.uniform(-6.0 / np.sqrt(dim), 6.0 / np.sqrt(dim), (num_relations, dim))
rel_emb /= np.linalg.norm(rel_emb, axis=1, keepdims=True)

# Training loop
loss_history = []
for epoch in range(1, 301):
    epoch_loss = 0.0
    for h, r, t in triples:
        # positive distance: d(h + r, t) using L1 norm
        diff_pos = ent_emb[h] + rel_emb[r] - ent_emb[t]
        d_pos = np.sum(np.abs(diff_pos))

        # create corrupted negative triple by corrupting head or tail
        if rng.random() < 0.5:
            h_corrupt = rng.integers(0, num_entities)
            diff_neg = ent_emb[h_corrupt] + rel_emb[r] - ent_emb[t]
            is_head = True
        else:
            t_corrupt = rng.integers(0, num_entities)
            diff_neg = ent_emb[h] + rel_emb[r] - ent_emb[t_corrupt]
            is_head = False
        d_neg = np.sum(np.abs(diff_neg))

        # Pairwise margin ranking loss
        loss = max(0.0, margin + d_pos - d_neg)
        epoch_loss += loss

        if loss > 0:
            # subgradient of L1 norm is sign(diff)
            grad_pos = np.sign(diff_pos)
            grad_neg = np.sign(diff_neg)

            # update positive triple embeddings
            ent_emb[h] -= lr * grad_pos
            rel_emb[r] -= lr * grad_pos
            ent_emb[t] += lr * grad_pos

            # update negative triple embeddings
            if is_head:
                ent_emb[h_corrupt] += lr * grad_neg
                rel_emb[r] += lr * grad_neg
                ent_emb[t] -= lr * grad_neg
            else:
                ent_emb[h] -= lr * grad_neg
                rel_emb[r] -= lr * grad_neg
                ent_emb[t_corrupt] += lr * grad_neg

    # re-normalize entity embeddings to unit sphere
    ent_emb /= np.maximum(np.linalg.norm(ent_emb, axis=1, keepdims=True), 1e-8)
    rel_emb /= np.maximum(np.linalg.norm(rel_emb, axis=1, keepdims=True), 1e-8)
    loss_history.append(epoch_loss / len(triples))

print(f"TransE Training Loss: {loss_history[0]:.4f} -> {loss_history[-1]:.4f}")


# Link Prediction Evaluation: Who developed PyTorch? (PyTorch, developed_by, ?)
def predict_tail(h_name, r_name):
    h = E[h_name]
    r = R[r_name]
    target = ent_emb[h] + rel_emb[r]
    # L1 distances to all entities
    dists = np.sum(np.abs(ent_emb - target), axis=1)
    ranks = np.argsort(dists)
    return [(entities[idx], dists[idx]) for idx in ranks]


print("\nLink Prediction: (? developed PyTorch):")
preds = predict_tail("PyTorch", "developed_by")
for rank, (name, d_val) in enumerate(preds[:3], 1):
    print(f"  #{rank}: {name:16s} translation distance = {d_val:.3f}")

print("\nLink Prediction: (? created Python):")
preds2 = predict_tail("Python", "created_by")
for rank, (name, d_val) in enumerate(preds2[:3], 1):
    print(f"  #{rank}: {name:16s} translation distance = {d_val:.3f}")

# Visualise entity embeddings in 2D with PCA
mean = ent_emb.mean(axis=0)
centered = ent_emb - mean
cov = centered.T @ centered
evals, evecs = np.linalg.eigh(cov)
ent_2d = centered @ evecs[:, -2:]
rel_2d = rel_emb @ evecs[:, -2:]

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Loss curve
ax[0].plot(loss_history, color="#d93025", lw=2)
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Margin Ranking Loss")
ax[0].set_title("TransE Training Loss Curve")
ax[0].grid(True, alpha=0.3)

# 2D Entity & Relation vector translations
ax[1].scatter(ent_2d[:, 0], ent_2d[:, 1], s=400, color="#1a73e8", edgecolors="black", zorder=3)
for i, name in enumerate(entities):
    ax[1].annotate(name.replace("_", " "), (ent_2d[i, 0], ent_2d[i, 1]),
                   textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")

# Draw a sample translation vector: PyTorch + developed_by -> Meta
p_pt = ent_2d[E["PyTorch"]]
p_meta = ent_2d[E["Meta"]]
ax[1].annotate("", xy=p_meta, xytext=p_pt,
               arrowprops=dict(arrowstyle="-|>", color="#188038", lw=2.2, mutation_scale=14))
mid = (p_pt + p_meta) / 2
ax[1].text(mid[0], mid[1] + 0.05, "developed_by", color="#188038", fontsize=8, fontweight="bold", ha="center")

ax[1].set_xlabel("PCA Component 1")
ax[1].set_ylabel("PCA Component 2")
ax[1].set_title("TransE 2D Embeddings: h + r ≈ t Translations")
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
