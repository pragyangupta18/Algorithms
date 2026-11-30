# title: RLHF: Reward Model & Policy Optimisation
# family: Alignment
# level: Advanced
# summary: Learn what humans prefer from pairwise comparisons, then steer a policy toward it without drifting too far.
# idea: Step 1: people compare two answers; a reward model is trained with the Bradley-Terry loss -log σ(r(winner) - r(loser)). Step 2: the language model (policy) is improved to maximise reward minus β·KL(policy || reference), where the KL term stops it from drifting into nonsense that merely exploits the reward model. Here "answers" are 6 candidate styles with hidden true quality; the policy is a softmax over them, updated with the exact policy gradient (REINFORCE in expectation).
# pros: Aligns models with human preferences | KL leash limits reward hacking
# cons: Reward models are imperfect proxies | Needs many human labels | Unstable at scale
# tags: RLHF, reward model, Bradley-Terry, KL penalty, policy gradient, alignment
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
K, F = 6, 8
feat = rng.normal(size=(K, F))  # features of each candidate answer
w_true = rng.normal(size=F)
true_q = feat @ w_true  # hidden "human" quality
print("true quality:", true_q.round(2), "-> best answer is", int(true_q.argmax()))

# --- 1. collect noisy human comparisons and fit a Bradley-Terry reward model
n_pairs = 300
a = rng.integers(0, K, n_pairs)
b = (a + rng.integers(1, K, n_pairs)) % K
p_a = 1 / (1 + np.exp(-(true_q[a] - true_q[b])))
a_wins = rng.random(n_pairs) < p_a
win, lose = np.where(a_wins, a, b), np.where(a_wins, b, a)

w = np.zeros(F)
bt_loss = []
for _ in range(400):
    diff = feat[win] - feat[lose]
    s = 1 / (1 + np.exp(-(diff @ w)))
    bt_loss.append(-np.log(s).mean())
    w += 0.5 * ((1 - s)[:, None] * diff).mean(0) - 0.01 * w
r_hat = feat @ w
rank_corr = np.corrcoef(np.argsort(np.argsort(true_q)), np.argsort(np.argsort(r_hat)))[0, 1]
print(f"reward model: BT loss {bt_loss[0]:.3f} -> {bt_loss[-1]:.3f}, rank correlation with truth {rank_corr:.2f}")
print("preference accuracy on training pairs:", round(float(((r_hat[win] > r_hat[lose])).mean()), 3))

# --- 2. policy optimisation with a KL leash to the reference policy
ref_logits = rng.normal(0, 0.5, K)
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
ref = softmax(ref_logits)


def optimise(beta, steps=600, lr=0.1):
    z = ref_logits.copy()
    out = []
    for _ in range(steps):
        pi = softmax(z)
        kl = (pi * np.log(pi / ref)).sum()
        # exact policy gradient of  E[r] - beta*KL
        obj_r = r_hat - beta * np.log(pi / ref)
        grad_pi = pi * (obj_r - (pi * obj_r).sum())
        z += lr * grad_pi * 4
        out.append(((pi * true_q).sum(), (pi * r_hat).sum(), kl))
    return softmax(z), np.array(out)


res = {}
for beta in [0.0, 0.3, 1.0, 3.0]:
    pi, tr = optimise(beta)
    res[beta] = (pi, tr)
    print(f"beta={beta:<3}: true quality {tr[0,0]:.2f} -> {tr[-1,0]:.2f}, proxy reward -> {tr[-1,1]:.2f}, KL to reference {tr[-1,2]:.2f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(bt_loss)
ax[0].set(title="Reward model: Bradley-Terry loss", xlabel="step")
ax[1].scatter(true_q, r_hat, s=60)
for i in range(K):
    ax[1].annotate(f"ans {i}", (true_q[i], r_hat[i]), textcoords="offset points", xytext=(5, 3))
ax[1].set(title="Learned reward vs hidden truth", xlabel="true quality", ylabel="reward model score")
x = np.arange(K)
wd = 0.2
ax[2].bar(x - 1.5 * wd, ref, wd, label="reference", color="C7")
for j, (beta, (pi, _)) in enumerate(res.items()):
    if beta in (0.3, 1.0, 3.0):
        ax[2].bar(x + (j - 1.5) * wd, pi, wd, label=f"β={beta}")
ax[2].set(title="Policy after RLHF: higher β stays near reference", xlabel="answer", ylabel="probability")
ax[2].legend()
plt.show()
