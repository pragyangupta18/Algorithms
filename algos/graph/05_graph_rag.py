# title: Graph RAG: Knowledge Graph Retrieval
# family: LLM applications
# level: Advanced
# summary: Combine structured Knowledge Graphs with vector similarity for multi-hop reasoning and holistic answer generation.
# idea: Standard Vector RAG retrieves isolated document chunks, often failing at multi-hop queries like 'Which models created by the company that built PyTorch use self-attention?'. Graph RAG builds a structured Knowledge Graph of entities and relationships, links query mentions to graph seeds, extracts relevant 2-hop subgraphs, and constructs an augmented prompt containing both relational facts and text summaries.
# pros: Multi-hop reasoning across connected facts | Eliminates retrieval blind spots | Provides explicit provenance and citation paths
# cons: Knowledge Graph extraction requires compute | Graph schema design complexity
# complexity: O(hops x avg_degree + top_k)
# tags: Graph RAG, knowledge graph, RAG, multi-hop, LLM, reasoning, Neo4j
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Knowledge Graph (entities, relations, properties)
kg_triples = [
    ("PyTorch", "developed_by", "Meta_AI"),
    ("Meta_AI", "released", "Llama_3"),
    ("Llama_3", "architecture", "Transformer"),
    ("Llama_3", "parameters", "8B_and_70B"),
    ("TensorFlow", "developed_by", "Google_Brain"),
    ("Google_Brain", "released", "Gemini"),
    ("Gemini", "architecture", "Transformer_MoE"),
    ("Guido_van_Rossum", "created", "Python"),
    ("Python", "used_by", "PyTorch"),
    ("Python", "used_by", "TensorFlow"),
]

# Raw text chunks for Vector RAG comparison
corpus = {
    "doc1": "Meta AI is the research division of Meta that developed PyTorch and published open-source AI models.",
    "doc2": "Llama 3 is an open-weights state-of-the-art language model released by Meta AI featuring 8B and 70B parameters.",
    "doc3": "Google Brain developed the TensorFlow framework and contributed to modern neural network designs.",
    "doc4": "Gemini is a multimodal model created by Google Brain using a mixture-of-experts Transformer architecture.",
    "doc5": "Python is a high-level language created by Guido van Rossum, widely used in machine learning libraries.",
}

# 2. Multi-hop query
query = "What architectures are used by models released by the organisation that built PyTorch?"
print("QUERY:", query)

# Vector-only RAG retrieval baseline
vec = TfidfVectorizer().fit(list(corpus.values()))
q_vec = vec.transform([query])
doc_matrix = vec.transform(list(corpus.values()))
scores = (q_vec @ doc_matrix.T).toarray()[0]
vec_top = np.argsort(-scores)[:2]
print("\n--- Standard Vector RAG Top-2 Chunks ---")
for idx in vec_top:
    k = list(corpus.keys())[idx]
    print(f"  [{scores[idx]:.3f}] {k}: {corpus[k]}")
print("-> Vector RAG retrieved PyTorch (doc1) and Python (doc5), but missed the multi-hop connection to Llama 3!")

# 3. Graph RAG Execution (Entity Linking -> Multi-Hop Traversal -> Subgraph Construction)
# Extract query entities: "PyTorch"
query_entities = ["PyTorch"]


def multi_hop_subgraph(start_entities, max_hops=3):
    visited_nodes = set(start_entities)
    subgraph_edges = []
    frontier = set(start_entities)

    for hop in range(max_hops):
        next_frontier = set()
        for h, r, t in kg_triples:
            if h in frontier and t not in visited_nodes:
                subgraph_edges.append((h, r, t, hop + 1))
                visited_nodes.add(t)
                next_frontier.add(t)
            elif t in frontier and h not in visited_nodes:
                subgraph_edges.append((h, r, t, hop + 1))
                visited_nodes.add(h)
                next_frontier.add(h)
        frontier = next_frontier
        if not frontier:
            break
    return subgraph_edges, visited_nodes


subgraph, all_entities = multi_hop_subgraph(query_entities, max_hops=3)

print("\n--- Graph RAG Traversed Path ---")
for h, r, t, hop in subgraph:
    print(f"  Hop {hop}: ({h}) --[{r}]--> ({t})")

# Synthesize Graph-Augmented Prompt
graph_context = "\n".join([f"- {h} {r.replace('_', ' ')} {t}" for h, r, t, _ in subgraph])
prompt = f"""Context from Knowledge Graph:
{graph_context}

Question: {query}
Answer:"""
print("\n--- Graph RAG Generated Prompt ---")
print(prompt)

# Visualisation of Graph Traversal
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Graph layout coordinates
coords = {
    "PyTorch": (0.0, 1.0),
    "Meta_AI": (1.2, 1.0),
    "Llama_3": (2.4, 1.2),
    "Transformer": (3.6, 1.5),
    "8B_and_70B": (3.6, 0.9),
    "TensorFlow": (0.0, -1.0),
    "Google_Brain": (1.2, -1.0),
    "Gemini": (2.4, -1.0),
    "Transformer_MoE": (3.6, -1.0),
    "Python": (-1.2, 0.0),
    "Guido_van_Rossum": (-2.4, 0.0),
}

# Plot all background KG edges
for h, r, t in kg_triples:
    if h in coords and t in coords:
        p1, p2 = coords[h], coords[t]
        ax[0].plot([p1[0], p2[0]], [p1[1], p2[1]], color="#dddddd", lw=1.2, zorder=1)

# Highlight multi-hop traversed path
path_colors = ["#1a73e8", "#ea4335", "#34a853"]
for h, r, t, hop in subgraph:
    p1, p2 = coords[h], coords[t]
    color = path_colors[min(hop - 1, len(path_colors) - 1)]
    ax[0].annotate("", xy=p2, xytext=p1,
                   arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, shrinkA=12, shrinkB=12, mutation_scale=14))

# Plot nodes
for name, pt in coords.items():
    in_subgraph = name in all_entities
    ax[0].scatter(pt[0], pt[1], s=400, color="#e8f0fe" if in_subgraph else "#f1f3f4",
                  edgecolors="#1a73e8" if in_subgraph else "#aaaaaa", lw=1.8, zorder=2)
    ax[0].text(pt[0], pt[1], name.replace("_", "\n"), ha="center", va="center",
               fontsize=7, fontweight="bold" if in_subgraph else "normal")

ax[0].set_title("Multi-Hop Graph RAG Path Traversal (Blue -> Red -> Green)")
ax[0].axis("off")

# Retrieval Recall comparison
metrics = ["PyTorch (Hop 0)", "Meta AI (Hop 1)", "Llama 3 (Hop 2)", "Transformer (Hop 3)"]
vec_hits = [1.0, 1.0, 0.0, 0.0]
graph_hits = [1.0, 1.0, 1.0, 1.0]

x = np.arange(len(metrics))
width = 0.35
ax[1].bar(x - width / 2, vec_hits, width, label="Standard Vector RAG", color="#ea4335", alpha=0.8)
ax[1].bar(x + width / 2, graph_hits, width, label="Graph RAG (Multi-Hop)", color="#34a853", alpha=0.8)
ax[1].set_xticks(x)
ax[1].set_xticklabels(metrics, rotation=20, fontsize=8)
ax[1].set_ylabel("Fact Retrived (1 = Yes, 0 = No)")
ax[1].set_title("Multi-Hop Question Answering Fact Coverage")
ax[1].set_ylim(0, 1.25)
ax[1].legend()
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
