# title: N-gram Language Model
# family: Language models
# level: Beginner
# summary: Predict the next word from the previous n-1 words using counts; measure it with perplexity.
# idea: A language model assigns probabilities to the next token. An n-gram model estimates P(next | previous n-1 words) by counting in a corpus. Unseen combinations get zero probability, so we smooth (add-k) and back off to shorter contexts. Perplexity, the exponentiated average surprise on held-out text, is the standard score: lower is better. Neural LMs replace the counting table with a learned function.
# pros: Trains instantly | Fully interpretable | Strong baseline
# cons: Context limited to n-1 words | Table grows exponentially | No generalisation across similar words
# tags: language model, perplexity, smoothing, n-gram, Markov
import numpy as np
from collections import Counter, defaultdict
import matplotlib.pyplot as plt

text = (
    "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . "
    "the dog saw the cat . a cat and a dog sat on a mat . the cat ate the fish . "
    "the dog ate the bone . a fish sat on a plate . the cat sat on the plate . "
    "the dog sat on the mat . the cat and the dog ate the fish and the bone . "
) * 6
toks = text.split()
split = int(0.85 * len(toks))
train, test = toks[:split], toks[split:]
V = sorted(set(toks))
vi = {w: i for i, w in enumerate(V)}


def build(n):
    ctx = defaultdict(Counter)
    for i in range(len(train) - n + 1):
        ctx[tuple(train[i : i + n - 1])][train[i + n - 1]] += 1
    return ctx


def prob(model, n, context, w, k):
    c = model.get(tuple(context[-(n - 1) :]) if n > 1 else (), Counter())
    return (c[w] + k) / (sum(c.values()) + k * len(V))


def perplexity(n, k):
    model = build(n)
    ll = 0
    for i in range(n - 1, len(test)):
        ll += np.log(prob(model, n, test[:i], test[i], k))
    return float(np.exp(-ll / (len(test) - n + 1)))


print("Perplexity on held-out text (lower is better):")
ppl = {}
for n in [1, 2, 3, 4]:
    ppl[n] = perplexity(n, 0.05)
    print(f"  {n}-gram: {ppl[n]:.2f}")

ks = [0.001, 0.01, 0.05, 0.2, 1, 3]
sm = [perplexity(3, k) for k in ks]
print("trigram perplexity vs smoothing k:", [round(s, 2) for s in sm])

rng = np.random.default_rng(1)
model = build(3)


def generate(n_words, seed=("the", "cat")):
    out = list(seed)
    for _ in range(n_words):
        c = model.get(tuple(out[-2:]))
        if not c:
            break
        w, p = zip(*c.items())
        out.append(rng.choice(w, p=np.array(p) / sum(p)))
    return " ".join(out)


print("\nSampled text:")
for _ in range(3):
    print(" ", generate(12))

# bigram transition heatmap
B = build(2)
M = np.zeros((len(V), len(V)))
for (a,), c in B.items():
    for b, f in c.items():
        M[vi[a], vi[b]] = f
M /= M.sum(1, keepdims=True).clip(1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].bar([f"{n}-gram" for n in ppl], ppl.values(), color="C0")
ax[0].set(title="Held-out perplexity by n", ylabel="perplexity")
ax[1].semilogx(ks, sm, "o-")
ax[1].set(title="Smoothing strength (trigram)", xlabel="add-k", ylabel="perplexity")
im = ax[2].imshow(M, cmap="magma")
ax[2].set(xticks=range(len(V)), yticks=range(len(V)), title="Bigram P(next | previous)")
ax[2].set_xticklabels(V, rotation=90, fontsize=7)
ax[2].set_yticklabels(V, fontsize=7)
plt.show()
