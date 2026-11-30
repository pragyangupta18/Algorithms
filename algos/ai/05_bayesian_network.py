# title: Bayesian Network: Reasoning Under Uncertainty
# family: Probabilistic reasoning
# level: Intermediate
# summary: A graph of cause and effect where evidence flows both ways: from symptoms back to causes.
# idea: A Bayesian network factorises a joint distribution along a directed graph: P(all) = ∏ P(node | parents). Given evidence we compute the posterior of any node by enumeration (sum the joint over hidden variables). Observing a common effect makes its causes compete ("explaining away"): learning the sprinkler was on lowers the probability that it rained. Used in diagnosis, risk and spam filters.
# pros: Interpretable causal structure | Handles missing evidence | Combines expert knowledge and data
# cons: Exact inference is NP-hard in general | Structure learning is hard
# complexity: Enumeration O(2^n) for n binary variables
# tags: Bayesian network, inference, explaining away, DAG, diagnosis
import itertools
import numpy as np
import matplotlib.pyplot as plt

# classic Cloudy -> (Sprinkler, Rain) -> WetGrass
vars_ = ["Cloudy", "Sprinkler", "Rain", "WetGrass"]
P_c = 0.5
P_s = {True: 0.1, False: 0.5}  # P(sprinkler | cloudy)
P_r = {True: 0.8, False: 0.2}  # P(rain | cloudy)
P_w = {(True, True): 0.99, (True, False): 0.9, (False, True): 0.9, (False, False): 0.0}  # P(wet | sprinkler, rain)


def joint(c, s, r, w):
    p = P_c if c else 1 - P_c
    p *= P_s[c] if s else 1 - P_s[c]
    p *= P_r[c] if r else 1 - P_r[c]
    pw = P_w[(s, r)]
    return p * (pw if w else 1 - pw)


def query(target, evidence):
    """P(target = True | evidence) by enumerating the joint distribution."""
    num = den = 0.0
    for vals in itertools.product([True, False], repeat=4):
        a = dict(zip(vars_, vals))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = joint(*vals)
        den += p
        if a[target]:
            num += p
    return num / den


print("total probability of the joint:", round(sum(joint(*v) for v in itertools.product([True, False], repeat=4)), 6))
cases = [
    ("prior P(Rain)", {}),
    ("P(Rain | WetGrass)", {"WetGrass": True}),
    ("P(Rain | WetGrass, Sprinkler)", {"WetGrass": True, "Sprinkler": True}),
    ("P(Rain | Cloudy)", {"Cloudy": True}),
    ("P(Rain | WetGrass, not Sprinkler)", {"WetGrass": True, "Sprinkler": False}),
]
vals = []
for name, ev in cases:
    p = query("Rain", ev)
    vals.append(p)
    print(f"{name:36s} = {p:.3f}")
print("-> explaining away: seeing the sprinkler on lowers belief in rain from "
      f"{vals[1]:.2f} to {vals[2]:.2f}")

# Monte Carlo check of one query by forward sampling + rejection
rng = np.random.default_rng(0)
N = 200000
c = rng.random(N) < P_c
s = rng.random(N) < np.where(c, P_s[True], P_s[False])
r = rng.random(N) < np.where(c, P_r[True], P_r[False])
pw = np.array([[P_w[(False, False)], P_w[(False, True)]], [P_w[(True, False)], P_w[(True, True)]]])[s.astype(int), r.astype(int)]
w = rng.random(N) < pw
print(f"sampling check of P(Rain | WetGrass): {r[w].mean():.3f} (exact {vals[1]:.3f})")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
pos = {"Cloudy": (1, 2), "Sprinkler": (0, 1), "Rain": (2, 1), "WetGrass": (1, 0)}
edges = [("Cloudy", "Sprinkler"), ("Cloudy", "Rain"), ("Sprinkler", "WetGrass"), ("Rain", "WetGrass")]
for a_, b_ in edges:
    ax[0].annotate("", xy=pos[b_], xytext=pos[a_], arrowprops=dict(arrowstyle="-|>", lw=2, color="C7", shrinkA=22, shrinkB=22))
for k, (x, y) in pos.items():
    ax[0].scatter(x, y, s=2600, c="#1a73e8")
    ax[0].text(x, y, k, ha="center", va="center", color="w", fontweight="bold", fontsize=9)
ax[0].set(xlim=(-0.6, 2.6), ylim=(-0.5, 2.5), title="The network (arrow = direct influence)", xticks=[], yticks=[])
ax[0].grid(False)
labs = ["prior", "| Wet", "| Wet,\nSprinkler", "| Cloudy", "| Wet,\nno Sprinkler"]
ax[1].bar(labs, vals, color=["C7", "C0", "C3", "C2", "C1"])
ax[1].set(title="P(Rain) changes as evidence arrives", ylabel="probability", ylim=(0, 1))
plt.show()
