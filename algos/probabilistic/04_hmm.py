# title: Hidden Markov Model (Viterbi)
# family: Sequential
# level: Advanced
# summary: Infer an unseen state sequence (weather) from noisy observations (activities).
# idea: An HMM has hidden states that follow a Markov chain and emit observations. The forward algorithm computes the likelihood of the data; Viterbi uses dynamic programming to find the single most likely hidden path; forward-backward gives each time step's state probabilities.
# pros: Elegant sequence model | Exact inference | Speech, bioinformatics, POS tagging
# cons: Markov assumption | Discrete states | Parameters need EM (Baum-Welch)
# complexity: O(T·N²)
# tags: viterbi, forward algorithm, markov chain
import numpy as np
import matplotlib.pyplot as plt

states = ["Sunny", "Rainy"]
obs_names = ["walk", "shop", "clean"]
A = np.array([[0.8, 0.2], [0.4, 0.6]])
B = np.array([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])
pi = np.array([0.6, 0.4])
rng = np.random.default_rng(4)
T = 40
z = [rng.choice(2, p=pi)]
for _ in range(T - 1):
    z.append(rng.choice(2, p=A[z[-1]]))
z = np.array(z)
o = np.array([rng.choice(3, p=B[s]) for s in z])

alpha = np.zeros((T, 2))
alpha[0] = pi * B[:, o[0]]
alpha[0] /= alpha[0].sum()
for t in range(1, T):
    alpha[t] = (alpha[t - 1] @ A) * B[:, o[t]]
    alpha[t] /= alpha[t].sum()
beta = np.ones((T, 2))
for t in range(T - 2, -1, -1):
    beta[t] = A @ (B[:, o[t + 1]] * beta[t + 1])
    beta[t] /= beta[t].sum()
gamma = alpha * beta
gamma /= gamma.sum(1, keepdims=True)
delta = np.zeros((T, 2))
psi = np.zeros((T, 2), int)
delta[0] = np.log(pi) + np.log(B[:, o[0]])
for t in range(1, T):
    cand = delta[t - 1][:, None] + np.log(A)
    psi[t] = cand.argmax(0)
    delta[t] = cand.max(0) + np.log(B[:, o[t]])
path = [delta[-1].argmax()]
for t in range(T - 1, 0, -1):
    path.append(psi[t][path[-1]])
path = np.array(path[::-1])
print(
    f"Viterbi accuracy: {(path == z).mean():.2f} | posterior-argmax accuracy: {(gamma.argmax(1) == z).mean():.2f} | chance for majority state: {max((z == 0).mean(), (z == 1).mean()):.2f}"
)

fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
ax[0].scatter(range(T), o, c=o, cmap="Set2", s=50)
ax[0].set(yticks=range(3), yticklabels=obs_names, title="Observations")
ax[1].step(range(T), z, where="mid", color="#34a853", lw=2, label="true")
ax[1].step(range(T), path + 0.05, where="mid", color="#ea4335", lw=2, ls="--", label="Viterbi")
ax[1].set(yticks=[0, 1], yticklabels=states, title="Hidden states")
ax[1].legend()
ax[2].fill_between(range(T), gamma[:, 1], color="#1a73e8", alpha=0.5, step="mid")
ax[2].set(ylim=(0, 1), title="P(Rainy | all observations)", xlabel="day")
plt.tight_layout()
plt.show()
