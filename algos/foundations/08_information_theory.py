# title: Information Theory: Entropy, KL & Cross-Entropy
# family: Mathematics
# level: Intermediate
# summary: Measure surprise and uncertainty: the maths behind decision trees, cross-entropy loss and t-SNE.
# idea: Entropy H(p) = -sum p log p is the average surprise of a distribution (maximal when uniform). Cross-entropy H(p,q) is the cost of describing p using a code built for q, and KL(p||q) = H(p,q) - H(p) is the extra cost. Minimising cross-entropy against the true labels is exactly the classification loss; information gain, the tree-splitting rule, is an entropy drop.
# pros: Principled loss functions | Quantifies how much a feature tells you
# cons: KL is asymmetric and infinite if q has zero where p does not | Needs probability estimates
# tags: entropy, KL divergence, cross-entropy, information gain, mutual information
import numpy as np
import matplotlib.pyplot as plt


def H(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def KL(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return (p[m] * np.log2(p[m] / q[m])).sum()


print("fair coin H =", H([.5, .5]), "| biased 0.9 coin H =", round(H([.9, .1]), 3), "| fair die H =", round(H([1/6]*6), 3))
p = np.array([0.7, 0.2, 0.1])
q = np.array([0.4, 0.4, 0.2])
cross = -(p * np.log2(q)).sum()
print(f"H(p)={H(p):.3f}  cross-entropy H(p,q)={cross:.3f}  KL(p||q)={KL(p,q):.3f}  check {H(p)+KL(p,q):.3f}")
print(f"KL is asymmetric: KL(p||q)={KL(p,q):.3f} vs KL(q||p)={KL(q,p):.3f}")

# information gain of a split (what a decision tree computes)
labels = np.array([1] * 9 + [0] * 5)
left, right = labels[[0, 1, 2, 3, 4, 5, 9, 10]], labels[[6, 7, 8, 11, 12, 13]]
pr = lambda a: [a.mean(), 1 - a.mean()]
gain = H(pr(labels)) - (len(left) * H(pr(left)) + len(right) * H(pr(right))) / len(labels)
print(f"information gain of the split = {gain:.3f} bits")

# mutual information between two discrete variables
rng = np.random.default_rng(0)
x = rng.integers(0, 3, 20000)
noise = rng.random(20000) < 0.2
y = np.where(noise, rng.integers(0, 3, 20000), x)
joint = np.histogram2d(x, y, bins=3)[0] / len(x)
mi = KL(joint.ravel(), np.outer(joint.sum(1), joint.sum(0)).ravel())
print(f"mutual information I(X;Y) = {mi:.3f} bits (X has H = {H(joint.sum(1)):.3f})")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
pp = np.linspace(0.001, 0.999, 300)
ax[0].plot(pp, [H([a, 1 - a]) for a in pp])
ax[0].set(title="Binary entropy: max at 50/50", xlabel="P(heads)", ylabel="bits")
w = 0.25
idx = np.arange(3)
ax[1].bar(idx - w, p, w, label="p (truth)")
ax[1].bar(idx, q, w, label="q (model)")
ax[1].set_title(f"KL(p||q) = {KL(p,q):.2f} bits")
ax[1].legend()
# cross-entropy loss for a binary label y=1 as the model's confidence changes
conf = np.linspace(0.01, 0.99, 200)
ax[2].plot(conf, -np.log(conf))
ax[2].set(title="Cross-entropy loss when truth = 1", xlabel="predicted probability", ylabel="loss", ylim=(0, 5))
plt.show()
