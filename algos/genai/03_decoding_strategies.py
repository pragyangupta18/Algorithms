# title: Decoding: Temperature, Top-k, Top-p & Beam Search
# family: Text generation
# level: Intermediate
# summary: Same model, different sampling rules: how LLMs trade determinism against creativity.
# idea: A language model outputs a probability for every next token; decoding decides which to pick. Greedy always takes the top one (repetitive). Temperature divides the logits to sharpen or flatten the distribution. Top-k keeps the k most likely tokens, top-p (nucleus) keeps the smallest set whose probability reaches p. Beam search keeps several partial sentences and returns the highest-probability one.
# pros: Controls style at inference time | No retraining needed
# cons: Greedy/beam can loop | High temperature loses coherence
# tags: temperature, top-k, nucleus, beam search, sampling
import numpy as np
import matplotlib.pyplot as plt

# a small bigram LM trained from text, used as the "model" whose distribution we decode
text = (
    "the cat sat on the mat . the cat saw the dog . the dog sat on the rug . "
    "the dog ate the bone . the cat ate the fish . a cat sat on a mat . a dog sat on a rug . "
    "the bird saw the cat . a bird sat on the rug . "
) * 8
toks = text.split()
V = sorted(set(toks))
vi = {w: i for i, w in enumerate(V)}
C = np.full((len(V), len(V)), 0.05)
for a, b in zip(toks, toks[1:]):
    C[vi[a], vi[b]] += 1
P = C / C.sum(1, keepdims=True)  # P[prev] = distribution over next token


def logits(prev):
    return np.log(P[vi[prev]])


def softmax(z, T=1.0):
    z = z / T
    e = np.exp(z - z.max())
    return e / e.sum()


def sample(prev, rng, T=1.0, k=None, p=None):
    pr = softmax(logits(prev), T)
    if k:
        cut = np.sort(pr)[-k]
        pr = np.where(pr >= cut, pr, 0)
    if p:
        order = np.argsort(-pr)
        keep = np.cumsum(pr[order]) - pr[order] < p
        mask = np.zeros_like(pr)
        mask[order[keep]] = 1
        pr = pr * mask
    pr = pr / pr.sum()
    return V[rng.choice(len(V), p=pr)]


def generate(rng, n=14, **kw):
    out = ["the"]
    for _ in range(n):
        out.append(sample(out[-1], rng, **kw))
    return " ".join(out)


def greedy(n=14):
    out = ["the"]
    for _ in range(n):
        out.append(V[int(np.argmax(P[vi[out[-1]]]))])
    return " ".join(out)


def beam(width=4, n=10):
    beams = [(0.0, ["the"])]
    for _ in range(n):
        cand = []
        for sc, seq in beams:
            lp = np.log(P[vi[seq[-1]]])
            for j in np.argsort(-lp)[:width]:
                cand.append((sc + lp[j], seq + [V[j]]))
        beams = sorted(cand, key=lambda x: -x[0])[:width]
    return beams[0]


rng = np.random.default_rng(4)
print("greedy      :", greedy())
for T in [0.3, 1.0, 2.5]:
    print(f"T={T:<3}       :", generate(rng, T=T))
print("top-k=2     :", generate(rng, k=2))
print("top-p=0.8   :", generate(rng, p=0.8))
sc, seq = beam()
print(f"beam (w=4)  : {' '.join(seq)}  [log-prob {sc:.2f}]")


# diversity: number of distinct sentences in 200 samples
def distinct(**kw):
    r = np.random.default_rng(0)
    return len({generate(r, n=8, **kw) for _ in range(200)})


Ts = [0.2, 0.5, 1.0, 1.5, 3.0]
div = [distinct(T=T) for T in Ts]
print("distinct sentences out of 200 for T =", Ts, "->", div)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
order = np.argsort(-P[vi["the"]])
w = 0.2
for i, T in enumerate([0.5, 1.0, 2.0]):
    pr = softmax(logits("the"), T)[order]
    ax[0].bar(np.arange(len(V)) + i * w, pr, w, label=f"T={T}")
ax[0].set_xticks(np.arange(len(V)) + w)
ax[0].set_xticklabels([V[j] for j in order], rotation=90, fontsize=7)
ax[0].set_title('P(next | "the") under temperature')
ax[0].legend()
pr = P[vi["the"]][order]
cum = np.cumsum(pr)
ax[1].bar(range(len(V)), pr, color="C4", alpha=0.6, label="probability")
ax[1].plot(cum, "C3o-", ms=3, label="cumulative (top-p)")
ax[1].axhline(0.8, color="k", ls="--", lw=1)
ax[1].set(title="Nucleus: keep tokens until cumulative >= p", xticks=[])
ax[1].legend()
ax[2].plot(Ts, div, "o-")
ax[2].set(title="Diversity grows with temperature", xlabel="temperature", ylabel="distinct sentences / 200")
plt.show()
