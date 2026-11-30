# title: Association Rules (Apriori) & Market Basket
# family: Pattern mining
# level: Intermediate
# summary: Find items that are bought together: support, confidence and lift.
# idea: Apriori finds frequent itemsets level by level, using the fact that every subset of a frequent itemset is frequent (so infrequent items are pruned early). Rules A→B are scored by support (how common), confidence (P(B|A)) and lift (how much more likely than chance).
# pros: Intuitive, interpretable rules
# cons: Combinatorial explosion | Many trivial rules
# tags: apriori, support, confidence, lift, market basket
import itertools
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
items = ["bread", "butter", "milk", "eggs", "beer", "diapers", "chips", "salsa", "coffee", "sugar"]
baskets = []
for _ in range(600):
    b = set(rng.choice(items, rng.integers(1, 4), replace=False))
    if rng.random() < 0.30:
        b |= {"bread", "butter"}
    if rng.random() < 0.20:
        b |= {"beer", "diapers"}
    if rng.random() < 0.25:
        b |= {"chips", "salsa"}
    if rng.random() < 0.20:
        b |= {"coffee", "sugar"}
    baskets.append(b)
n = len(baskets)
sup = lambda s: sum(set(s) <= b for b in baskets) / n
level = [(i,) for i in items if sup([i]) >= 0.08]
frequent = {s: sup(s) for s in level}
while level:
    cands = {
        tuple(sorted(set(a) | set(b)))
        for a in level
        for b in level
        if len(set(a) | set(b)) == len(a) + 1
    }
    level = [c for c in cands if sup(c) >= 0.08]
    frequent.update({c: sup(c) for c in level})
rules = []
for s in frequent:
    if len(s) < 2:
        continue
    for r in range(1, len(s)):
        for a in itertools.combinations(s, r):
            c = tuple(x for x in s if x not in a)
            conf = frequent[s] / sup(a)
            rules.append((a, c, frequent[s], conf, conf / sup(c)))
rules = sorted(
    [r for r in rules if r[3] >= 0.5 and len(r[0]) == 1 and len(r[1]) == 1], key=lambda r: -r[4]
)
print(f"{len(frequent)} frequent itemsets, {len(rules)} rules. Top one-to-one rules by lift:")
for a, c, s, cf, l in rules[:6]:
    print(
        f"  {' + '.join(a):16} -> {' + '.join(c):10} support {s:.2f} confidence {cf:.2f} lift {l:.2f}"
    )
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sc = ax[0].scatter(
    [r[2] for r in rules], [r[3] for r in rules], c=[r[4] for r in rules], cmap="viridis", s=40
)
plt.colorbar(sc, label="lift")
ax[0].set(title="Rules: support vs confidence", xlabel="support", ylabel="confidence")
top = sorted(frequent.items(), key=lambda kv: -kv[1])[:12]
ax[1].barh([" + ".join(k) for k, _ in top][::-1], [v for _, v in top][::-1], color="#1a73e8")
ax[1].set_title("Most frequent itemsets")
plt.tight_layout()
plt.show()
