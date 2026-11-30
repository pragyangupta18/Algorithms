# title: Word Embeddings (Skip-gram)
# family: NLP
# level: Advanced
# summary: Learn vectors for words so that words used in similar contexts end up close together.
# idea: Skip-gram trains a tiny network to predict the surrounding words from a centre word. The hidden layer weights become word vectors. Words sharing contexts (cat, dog) get similar vectors, which gives meaningful distances and even analogies.
# pros: Dense meaningful vectors | Unsupervised
# cons: One vector per word (no polysemy) | Needs lots of text
# tags: word2vec, embeddings, NLP
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

corpus = """the cat chases the mouse . the dog chases the cat . the cat drinks milk . the dog eats meat .
the king rules the land . the queen rules the land . the king loves the queen . the man loves the woman .
the woman drinks tea . the man drinks coffee . the dog loves the man . the cat loves the woman .
the mouse eats cheese . the king eats meat . the queen drinks tea . a man walks the dog . a woman walks the cat""".split()
corpus = corpus * 10
vocab = sorted(set(corpus))
w2i = {w: i for i, w in enumerate(vocab)}
V, D = len(vocab), 12
rng = np.random.default_rng(0)
W_in = rng.normal(0, 0.3, (V, D))
W_out = rng.normal(0, 0.3, (D, V))
pairs = [
    (w2i[corpus[i]], w2i[corpus[j]])
    for i in range(len(corpus))
    for j in range(max(0, i - 2), min(len(corpus), i + 3))
    if i != j
]
pairs = np.array(pairs)
losses = []
for epoch in range(150):
    rng.shuffle(pairs)
    tot = 0
    for s in range(0, len(pairs), 128):
        c, o = pairs[s : s + 128, 0], pairs[s : s + 128, 1]
        h = W_in[c]
        z = h @ W_out
        e = np.exp(z - z.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        tot -= np.log(p[range(len(o)), o]).sum()
        dz = p.copy()
        dz[range(len(o)), o] -= 1
        dz /= len(o)
        gh = dz @ W_out.T
        W_out -= 1.5 * h.T @ dz
        np.add.at(W_in, c, -1.5 * gh)
    losses.append(tot / len(pairs))
E = W_in / np.linalg.norm(W_in, axis=1, keepdims=True)


def nearest(w, k=3):
    s = E @ E[w2i[w]]
    return [vocab[i] for i in np.argsort(-s)[1 : k + 1]]


for w in ("king", "cat", "drinks", "man"):
    print(f"nearest to {w!r:9}: {nearest(w)}")

Z = PCA(2).fit_transform(E)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].plot(losses)
ax[0].set(title="Skip-gram loss", xlabel="epoch")
ax[1].scatter(*Z.T, s=20)
for w, (x, y) in zip(vocab, Z):
    ax[1].annotate(w, (x, y), fontsize=9, xytext=(3, 3), textcoords="offset points")
ax[1].set_title("Word vectors (PCA to 2-D)")
plt.show()
