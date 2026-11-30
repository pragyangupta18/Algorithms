# title: Retrieval-Augmented Generation (RAG)
# family: LLM applications
# level: Intermediate
# summary: Retrieve the most relevant passages with TF-IDF similarity, then hand them to a generator as context.
# idea: LLMs forget facts and hallucinate. RAG fixes this by looking things up first: split documents into chunks, turn each chunk and the question into vectors, take the nearest chunks by cosine similarity, and put them in the prompt. Retrieval quality decides answer quality, so we measure it with recall@k on questions with known answers. Real systems use learned embeddings; TF-IDF shows the same pipeline with no model download.
# pros: Grounded, up-to-date answers | No retraining to add knowledge | Citations are possible
# cons: Bad retrieval means bad answers | Chunking choices matter | Extra latency
# tags: RAG, retrieval, TF-IDF, cosine similarity, chunking, recall@k
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

docs = {
    "python": "Python is a high level programming language known for readable syntax. Guido van Rossum created Python in 1991.",
    "numpy": "NumPy provides fast n-dimensional arrays and vectorised math. Broadcasting lets arrays of different shapes combine.",
    "pandas": "Pandas offers DataFrames for tabular data with groupby, merge and missing value handling.",
    "kmeans": "K-means clustering assigns points to the nearest centroid and then moves each centroid to the mean of its points.",
    "tree": "A decision tree splits data on features to maximise information gain or reduce Gini impurity.",
    "gbm": "Gradient boosting builds trees one after another, each fitting the residual errors of the previous trees.",
    "cnn": "Convolutional neural networks slide small filters over images to detect edges, textures and shapes.",
    "rnn": "Recurrent networks process sequences step by step and keep a hidden state as memory.",
    "transformer": "Transformers use self-attention so every token can look at every other token in parallel.",
    "gan": "A GAN trains a generator against a discriminator until generated samples look real.",
    "rl": "Reinforcement learning agents learn a policy by maximising cumulative reward through trial and error.",
    "bayes": "Bayes rule updates a prior belief with evidence to produce a posterior probability.",
}
questions = [
    ("Which clustering method updates group centres by averaging?", "kmeans"),
    ("How can words in a sentence all interact simultaneously?", "transformer"),
    ("Which network has memory for ordered data like text?", "rnn"),
    ("What tool handles tables, joins and aggregation in Python?", "pandas"),
    ("Which model pits two networks against each other?", "gan"),
    ("How do I revise a belief after seeing data?", "bayes"),
    ("Which ensemble corrects mistakes of previous learners?", "gbm"),
    ("Which network scans pictures with small windows?", "cnn"),
    ("How does an agent improve from rewards?", "rl"),
    ("Which splitting rule uses entropy to choose features?", "tree"),
]
names = list(docs)
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(list(docs.values()))
D = vec.transform(docs.values())


def retrieve(q, k=3):
    s = (vec.transform([q]) @ D.T).toarray()[0]
    idx = np.argsort(-s)[:k]
    return idx, s


def recall(k, vect=vec, Dm=D):
    hit = 0
    for q, gold in questions:
        s = (vect.transform([q]) @ Dm.T).toarray()[0]
        hit += gold in [names[i] for i in np.argsort(-s)[:k]]
    return hit / len(questions)


q, gold = questions[0]
idx, scores = retrieve(q)
print("QUESTION:", q)
for i in idx:
    print(f"  [{scores[i]:.2f}] {names[i]}: {docs[names[i]][:70]}...")
prompt = "Answer using only the context.\n\nContext:\n" + "\n".join(f"- {docs[names[i]]}" for i in idx[:2]) + f"\n\nQuestion: {q}\nAnswer:"
print("\nPROMPT SENT TO THE LLM:\n" + prompt)

ks = [1, 2, 3, 5]
rec = [recall(k) for k in ks]
print("\nrecall@k:", dict(zip(ks, np.round(rec, 2))))
unigram = TfidfVectorizer(stop_words="english").fit(list(docs.values()))
print("recall@1 unigram TF-IDF:", recall(1, unigram, unigram.transform(docs.values())))

S = np.array([(vec.transform([q]) @ D.T).toarray()[0] for q, _ in questions])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
im = ax[0].imshow(S, cmap="Blues")
ax[0].set(xticks=range(len(names)), yticks=range(len(questions)), title="Question x document similarity")
ax[0].set_xticklabels(names, rotation=70)
ax[0].set_yticklabels([f"Q{i+1} (-> {g})" for i, (_, g) in enumerate(questions)], fontsize=8)
ax[0].grid(False)
for i, (_, g) in enumerate(questions):
    ax[0].add_patch(plt.Rectangle((names.index(g) - 0.5, i - 0.5), 1, 1, fill=False, ec="C3", lw=2))
ax[1].plot(ks, rec, "o-")
ax[1].set(title="Retrieval recall@k", xlabel="k passages retrieved", ylim=(0, 1.05))
plt.show()
