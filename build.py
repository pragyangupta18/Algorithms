"""Build site/catalog.json from algos/**/*.py and algos/roadmap.json.

Each algorithm file starts with a metadata header of `# key: value` lines:

    # title: K-Means Clustering
    # family: Centroid-based
    # level: Beginner            (Beginner | Intermediate | Advanced)
    # summary: One line description.
    # idea: How it works in 2-3 sentences.
    # pros: a | b | c
    # cons: a | b
    # complexity: O(n k t)       (optional)
    # tags: a, b, c              (optional)

Everything after the header is the runnable code shown in the editor.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
ALGOS = ROOT / "algos"
OUT = ROOT / "site" / "catalog.json"
REQUIRED = ["title", "family", "level", "summary", "idea"]
LEVELS = {"Beginner", "Intermediate", "Advanced"}

DOCS_MAP = {
    # Classification
    "classification/logistic_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
    "classification/knn": "https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html",
    "classification/naive_bayes": "https://scikit-learn.org/stable/modules/naive_bayes.html",
    "classification/svm": "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html",
    "classification/decision_tree": "https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html",
    "classification/perceptron": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html",
    "classification/lda_qda": "https://scikit-learn.org/stable/modules/lda_qda.html",
    "classification/classifier_comparison": "https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html",
    # Clustering
    "clustering/kmeans": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html",
    "clustering/kmeans_variants": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html",
    "clustering/hierarchical": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html",
    "clustering/divisive": "https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering",
    "clustering/dbscan": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html",
    "clustering/optics_hdbscan": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html",
    "clustering/gmm": "https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html",
    "clustering/spectral": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html",
    "clustering/meanshift_affinity_birch": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MeanShift.html",
    "clustering/comparison": "https://scikit-learn.org/stable/auto_examples/cluster/plot_cluster_comparison.html",
    # Regression
    "regression/linear_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html",
    "regression/polynomial_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html",
    "regression/regularized_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html",
    "regression/support_vector_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html",
    "regression/tree_and_knn_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html",
    "regression/gradient_descent_regression": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDRegressor.html",
    # Ensemble
    "ensemble/bagging": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingClassifier.html",
    "ensemble/random_forest": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html",
    "ensemble/adaboost": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html",
    "ensemble/gradient_boosting": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html",
    "ensemble/modern_boosting": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html",
    "ensemble/stacking_voting": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html",
    # Dimensionality Reduction
    "dimred/pca": "https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html",
    "dimred/kernel_pca_svd": "https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html",
    "dimred/tsne": "https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html",
    "dimred/manifold_zoo": "https://scikit-learn.org/stable/modules/manifold.html",
    "dimred/lda_ica_nmf": "https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html",
    "dimred/autoencoder": "https://pytorch.org/docs/stable/nn.html#linear",
    # Anomaly
    "anomaly/outlier_detectors": "https://scikit-learn.org/stable/modules/outlier_detection.html",
    "anomaly/statistical": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    # Data Science
    "datascience/model_evaluation": "https://scikit-learn.org/stable/modules/model_evaluation.html",
    "datascience/bias_variance_tuning": "https://scikit-learn.org/stable/modules/grid_search.html",
    "datascience/eda_feature_engineering": "https://scikit-learn.org/stable/modules/compose.html",
    "datascience/hypothesis_testing": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "datascience/time_series": "https://pandas.pydata.org/docs/user_guide/timeseries.html",
    "datascience/recommender": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.svds.html",
    "datascience/text_mining": "https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction",
    "datascience/association_rules": "https://docs.python.org/3/library/itertools.html",
    "datascience/class_imbalance": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html",
    "datascience/explainability": "https://scikit-learn.org/stable/modules/permutation_importance.html",
    "datascience/drift_detection": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html",
    # Foundations
    "foundations/numpy_essentials": "https://numpy.org/doc/stable/user/quickstart.html",
    "foundations/pandas_essentials": "https://pandas.pydata.org/docs/user_guide/index.html",
    "foundations/sql_basics": "https://docs.python.org/3/library/sqlite3.html",
    "foundations/probability_distributions": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "foundations/conditional_probability": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "foundations/linear_algebra": "https://numpy.org/doc/stable/reference/routines.linalg.html",
    "foundations/calculus_gradients": "https://numpy.org/doc/stable/reference/generated/numpy.gradient.html",
    "foundations/information_theory": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html",
    # Deep Learning
    "deep/mlp_backprop": "https://pytorch.org/docs/stable/nn.html#linear",
    "deep/optimizers": "https://pytorch.org/docs/stable/optim.html",
    "deep/activations_regularization": "https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity",
    "deep/cnn": "https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html",
    "deep/rnn": "https://pytorch.org/docs/stable/generated/torch.nn.RNN.html",
    "deep/lstm": "https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html",
    "deep/attention_transformer": "https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
    "deep/gan": "https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html",
    "deep/word_embeddings": "https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html",
    "deep/vae": "https://pytorch.org/docs/stable/distributions.html",
    "deep/som_hopfield": "https://numpy.org/doc/stable/reference/routines.linalg.html",
    # GenAI & LLMs
    "genai/bpe_tokenizer": "https://huggingface.co/docs/tokenizers/index",
    "genai/ngram_language_model": "https://docs.python.org/3/library/collections.html#collections.defaultdict",
    "genai/decoding_strategies": "https://huggingface.co/docs/transformers/generation_strategies",
    "genai/tiny_gpt": "https://pytorch.org/docs/stable/generated/torch.nn.TransformerDecoder.html",
    "genai/rag_retrieval": "https://huggingface.co/docs/transformers/model_doc/rag",
    "genai/vector_search": "https://github.com/facebookresearch/faiss/wiki",
    "genai/diffusion": "https://huggingface.co/docs/diffusers/index",
    "genai/lora": "https://huggingface.co/docs/peft/conceptual_guides/lora",
    "genai/rlhf": "https://huggingface.co/docs/trl/index",
    "genai/quantisation": "https://huggingface.co/docs/transformers/quantization",
    "genai/dpo_alignment": "https://huggingface.co/docs/trl/dpo_trainer",
    "genai/moe_mixture_of_experts": "https://huggingface.co/blog/moe",
    "genai/kv_cache_speculative_decoding": "https://huggingface.co/docs/transformers/llm_tutorial",
    "genai/prompt_reasoning_react": "https://arxiv.org/abs/2210.03629",
    "genai/clip_multimodal": "https://huggingface.co/docs/transformers/model_doc/clip",
    # Graph AI
    "graph/graph_analytics_pagerank": "https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html",
    "graph/community_detection": "https://networkx.org/documentation/stable/reference/algorithms/community.html",
    "graph/node_embeddings_node2vec": "https://networkx.org/documentation/stable/reference/algorithms/index.html",
    "graph/knowledge_graph_embeddings": "https://pykeen.readthedocs.io/en/stable/api/pykeen.models.TransE.html",
    "graph/graph_rag": "https://networkx.org/documentation/stable/reference/algorithms/shortest_paths.html",
    "graph/gnn_message_passing": "https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html",
    # Data Systems & Vector DBs
    "dataops/hnsw_vector_indexing": "https://github.com/nmslib/hnswlib",
    "dataops/product_quantization": "https://github.com/facebookresearch/faiss/wiki/Faiss-indexes",
    "dataops/columnar_storage_parquet": "https://parquet.apache.org/docs/overview/",
    "dataops/lsm_tree_kv_store": "https://rocksdb.org/docs/getting-started.html",
    "dataops/bloom_filter_counting": "https://docs.python.org/3/library/hashlib.html",
    # Classical AI
    "ai/minimax_alphabeta": "https://docs.python.org/3/library/functions.html#max",
    "ai/constraint_satisfaction": "https://docs.python.org/3/library/collections.html#collections.deque",
    "ai/astar_planning": "https://docs.python.org/3/library/heapq.html",
    "ai/sat_dpll": "https://docs.python.org/3/library/stdtypes.html#set",
    "ai/bayesian_network": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "ai/fuzzy_logic": "https://numpy.org/doc/stable/reference/generated/numpy.fmin.html",
    "ai/computer_vision_basics": "https://scipy.github.io/devdocs/reference/ndimage.html",
    # Classic CS
    "classic/sorting": "https://docs.python.org/3/howto/sorting.html",
    "classic/graph_search": "https://docs.python.org/3/library/collections.html#collections.deque",
    "classic/dynamic_programming": "https://docs.python.org/3/library/functools.html#functools.lru_cache",
    "classic/minimum_spanning_tree": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.minimum_spanning_tree.html",
    "classic/fft": "https://numpy.org/doc/stable/reference/routines.fft.html",
    "classic/searching_hashing": "https://docs.python.org/3/library/bisect.html",
    "classic/monte_carlo_life": "https://scipy.github.io/devdocs/reference/generated/scipy.signal.convolve2d.html",
    # Probabilistic
    "probabilistic/bayesian_inference": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "probabilistic/mcmc": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "probabilistic/gaussian_process": "https://scikit-learn.org/stable/modules/gaussian_process.html",
    "probabilistic/hmm": "https://docs.scipy.org/doc/scipy/reference/stats.html",
    "probabilistic/kalman_filter": "https://numpy.org/doc/stable/reference/routines.linalg.html",
    # Optimization
    "optimization/gradient_descent": "https://docs.scipy.org/doc/scipy/reference/optimize.html",
    "optimization/newton_bfgs": "https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html",
    "optimization/genetic_algorithm": "https://docs.scipy.org/doc/scipy/reference/optimize.html",
    "optimization/annealing_pso": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.dual_annealing.html",
    "optimization/linear_programming": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html",
    # Reinforcement Learning
    "rl/bandits": "https://gymnasium.farama.org/",
    "rl/q_learning": "https://gymnasium.farama.org/",
    "rl/sarsa_vs_qlearning": "https://gymnasium.farama.org/",
    "rl/policy_gradient_dqn": "https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html",
}


def parse(path: Path):
    meta, lines = {}, path.read_text().split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        m = re.match(r"#\s*(\w+):\s*(.*)$", lines[i])
        if m:
            meta[m.group(1)] = m.group(2).strip()
        i += 1
    code = "\n".join(lines[i:]).strip("\n") + "\n"
    return meta, code


def main():
    cats = json.loads((ALGOS / "categories.json").read_text())
    cat_ids = [c["id"] for c in cats]
    algos, errors = [], []
    for cat in cat_ids:
        for f in sorted((ALGOS / cat).glob("*.py")):
            meta, code = parse(f)
            missing = [k for k in REQUIRED if not meta.get(k)]
            if missing:
                errors.append(f"{f.relative_to(ROOT)}: missing {missing}")
                continue
            if meta["level"] not in LEVELS:
                errors.append(f"{f.relative_to(ROOT)}: bad level {meta['level']!r}")
                continue
            algo_id = cat + "/" + re.sub(r"^\d+_", "", f.stem)
            docs_url = meta.get("docs") or DOCS_MAP.get(algo_id, "https://docs.python.org/3/")
            algos.append(
                {
                    "id": algo_id,
                    "category": cat,
                    "family": meta["family"],
                    "title": meta["title"],
                    "level": meta["level"],
                    "summary": meta["summary"],
                    "idea": meta["idea"],
                    "pros": [s.strip() for s in meta.get("pros", "").split("|") if s.strip()],
                    "cons": [s.strip() for s in meta.get("cons", "").split("|") if s.strip()],
                    "complexity": meta.get("complexity", ""),
                    "tags": [s.strip() for s in meta.get("tags", "").split(",") if s.strip()],
                    "docs_url": docs_url,
                    "code": code,
                }
            )
    ids = {a["id"] for a in algos}

    roadmap = []
    rm = ALGOS / "roadmap.json"
    if rm.exists():
        roadmap = json.loads(rm.read_text())["stages"]
        for st in roadmap:
            for aid in st.get("algos", []):
                if aid not in ids:
                    errors.append(f"roadmap stage {st['id']}: unknown algorithm {aid!r}")
        used = {aid for st in roadmap for aid in st.get("algos", [])}
        for aid in sorted(ids - used):
            print(f"note: {aid} is not in any roadmap stage")
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    for c in cats:
        c["count"] = sum(1 for a in algos if a["category"] == c["id"])
    payload = json.dumps({"categories": cats, "algorithms": algos, "roadmap": roadmap}, separators=(",", ":"))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(payload)
    docs_out = ROOT / "docs" / "catalog.json"
    if (ROOT / "docs").exists():
        docs_out.write_text(payload)
    print(
        f"catalog.json: {len(algos)} algorithms in {len(cats)} categories, "
        f"{len(roadmap)} roadmap stages ({OUT.stat().st_size / 1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
