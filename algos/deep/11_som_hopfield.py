# title: Self-Organising Map & Hopfield Network
# family: Unsupervised neural
# level: Advanced
# summary: Two classic brain-inspired networks: one organises data on a grid, one recalls stored memories.
# idea: A SOM has a grid of neurons; for each input the best-matching unit and its neighbours move toward it, so the grid unfolds to cover the data while preserving topology. A Hopfield network stores patterns in symmetric weights and recovers a stored pattern from a corrupted cue by repeatedly updating neurons to lower its energy.
# pros: SOM gives topology-preserving maps | Hopfield is associative memory
# cons: Hopfield capacity ≈ 0.14·N patterns | SOM needs tuning
# tags: SOM, kohonen, hopfield, associative memory
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
# ---- SOM: map a ring-shaped cloud onto a 10x10 grid
t = rng.uniform(0, 2 * np.pi, 800)
r = rng.uniform(0.6, 1, 800)
X = np.c_[r * np.cos(t), r * np.sin(t)]
G = 10
W = rng.uniform(-0.3, 0.3, (G, G, 2))
gi, gj = np.meshgrid(range(G), range(G), indexing="ij")
T = 4000
for it in range(T):
    x = X[rng.integers(len(X))]
    lr = 0.5 * (1 - it / T)
    sigma = 4 * (1 - it / T) + 0.6
    bi, bj = np.unravel_index(((W - x) ** 2).sum(-1).argmin(), (G, G))
    h = np.exp(-((gi - bi) ** 2 + (gj - bj) ** 2) / (2 * sigma**2))[..., None]
    W += lr * h * (x - W)


# ---- Hopfield: store three 10x10 letters, recall from noisy versions
def pat(s):
    return np.array([1 if c == "#" else -1 for c in s.replace("\n", "")])


letters = {
    "T": "##########\n....##....\n....##....\n....##....\n....##....\n....##....\n....##....\n....##....\n....##....\n....##....",
    "H": "##......##\n##......##\n##......##\n##......##\n##########\n##########\n##......##\n##......##\n##......##\n##......##",
    "O": ".########.\n##########\n##......##\n##......##\n##......##\n##......##\n##......##\n##......##\n##########\n.########.",
}
P = np.array([pat(s) for s in letters.values()])
Wh = (P.T @ P) / 100.0
np.fill_diagonal(Wh, 0)


def recall(s, steps=6):
    s = s.copy()
    hist = [s.copy()]
    for _ in range(steps):
        for i in rng.permutation(100):
            s[i] = 1 if Wh[i] @ s >= 0 else -1
        hist.append(s.copy())
    return hist


noisy = P[1].copy()
flip = rng.choice(100, 22, replace=False)
noisy[flip] *= -1
hist = recall(noisy)
print("Hopfield recovered 'H' exactly:", bool((hist[-1] == P[1]).all()))

fig = plt.figure(figsize=(14, 4))
a = fig.add_subplot(1, 4, 1)
a.scatter(*X.T, s=3, color="#dadce0")
for i in range(G):
    a.plot(*W[i].T, color="#ea4335", lw=1)
    a.plot(*W[:, i].T, color="#ea4335", lw=1)
a.scatter(*W.reshape(-1, 2).T, s=12, color="#1a73e8")
a.set_title("SOM grid fitted to a ring")
a.set_aspect("equal")
for k, (h, name) in enumerate([(P[1], "stored 'H'"), (noisy, "noisy cue"), (hist[-1], "recalled")]):
    a = fig.add_subplot(1, 4, 2 + k)
    a.imshow(h.reshape(10, 10), cmap="gray_r")
    a.set_title(name)
    a.axis("off")
plt.show()
