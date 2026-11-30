# title: Tokenisation: Byte-Pair Encoding
# family: Text to tokens
# level: Intermediate
# summary: Learn a subword vocabulary by repeatedly merging the most frequent pair of symbols, as GPT tokenisers do.
# idea: Models cannot read letters or words directly, they read integer token ids. Word vocabularies blow up and miss rare words; characters make sequences too long. BPE starts from characters and repeatedly merges the most frequent adjacent pair into a new symbol, so common words become one token and rare words split into reusable pieces.
# pros: No out-of-vocabulary words | Compact sequences | Language-agnostic
# cons: Splits numbers and rare words oddly | Vocabulary is fixed after training
# complexity: O(V x corpus) for naive training
# tags: BPE, tokenizer, subword, vocabulary, GPT
from collections import Counter
import matplotlib.pyplot as plt

corpus = (
    "the lower the price the lower the demand. a newer model is slower to train but the "
    "newest model is lowest in error. learning to learn is the lowest hanging fruit. "
    "the model learns the new words and the model lowers the loss. " * 3
)
words = corpus.replace(".", " .").split()
# each word is a tuple of symbols ending with an end-of-word marker
vocab = Counter(tuple(w) + ("_",) for w in words)


def pair_counts(vocab):
    c = Counter()
    for sym, f in vocab.items():
        for a, b in zip(sym, sym[1:]):
            c[(a, b)] += f
    return c


def merge(vocab, pair):
    out = Counter()
    for sym, f in vocab.items():
        new, i = [], 0
        while i < len(sym):
            if i < len(sym) - 1 and (sym[i], sym[i + 1]) == pair:
                new.append(sym[i] + sym[i + 1])
                i += 2
            else:
                new.append(sym[i])
                i += 1
        out[tuple(new)] += f
    return out


def n_tokens(vocab):
    return sum(len(s) * f for s, f in vocab.items())


merges, seq_len = [], [n_tokens(vocab)]
print("characters only:", seq_len[0], "tokens")
for step in range(40):
    pc = pair_counts(vocab)
    if not pc:
        break
    best = max(pc, key=pc.get)
    merges.append(best)
    vocab = merge(vocab, best)
    seq_len.append(n_tokens(vocab))
    if step < 8:
        print(f"merge {step+1}: {best[0]!r} + {best[1]!r} -> {best[0]+best[1]!r} (count {pc[best]})")
print("after 40 merges:", seq_len[-1], "tokens")


def encode(word):
    sym = list(word) + ["_"]
    for a, b in merges:
        i = 0
        while i < len(sym) - 1:
            if sym[i] == a and sym[i + 1] == b:
                sym[i : i + 2] = [a + b]
            else:
                i += 1
    return sym


for w in ["lower", "newest", "slowest", "unlearnable"]:
    print(f"{w:12s} -> {encode(w)}")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].plot(seq_len, "o-", ms=3)
ax[0].set(title="Corpus length in tokens shrinks with merges", xlabel="merges", ylabel="tokens")
toks = Counter()
for s, f in vocab.items():
    for t in s:
        toks[t] += f
top = toks.most_common(12)
ax[1].barh([repr(t) for t, _ in top][::-1], [c for _, c in top][::-1], color="C4")
ax[1].set_title("Most frequent tokens after training")
plt.show()
