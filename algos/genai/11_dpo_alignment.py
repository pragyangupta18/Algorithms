# title: DPO: Direct Preference Optimisation
# family: Alignment
# level: Advanced
# summary: Align language models to human preferences directly without training a separate reward model or RL loop.
# idea: Standard RLHF requires training a proxy reward model and running unstable PPO policy gradient loops. Direct Preference Optimisation (DPO) derives an exact closed-form relation between the optimal policy and the reward: r(x,y) = β·log(π_θ(y|x) / π_ref(y|x)). This directly re-parameterises the Bradley-Terry preference loss: L_DPO = -E [ log σ( β·log(π_θ(y_w)/π_ref(y_w)) - β·log(π_θ(y_l)/π_ref(y_l)) ) ], making alignment as simple, stable, and fast as binary cross-entropy.
# pros: No separate reward model needed | Eliminates unstable RL loops | Much faster training and lower GPU memory
# cons: Requires high-quality offline preference pairs (y_winner, y_loser) | Does not explore online during training
# complexity: O(batch_size x seq_len) per step
# tags: DPO, alignment, RLHF, preference, LLM, Bradley-Terry
import numpy as np
import matplotlib.pyplot as plt

# Simulate a toy vocabulary of 8 response styles/actions with hidden true human preference scores
rng = np.random.default_rng(42)
K = 8
true_rewards = np.array([-1.2, 0.4, 2.5, -0.8, 3.2, -2.1, 1.1, 0.0])  # style 4 is best, style 5 is worst
best_style = int(np.argmax(true_rewards))
print(f"True hidden quality across 8 styles: {true_rewards.round(2)} (Best: style #{best_style})")

# Generate offline preference dataset: (prompt, y_winner, y_loser)
n_pairs = 600
win_indices = []
lose_indices = []
for _ in range(n_pairs):
    i, j = rng.choice(K, 2, replace=False)
    # Bradley-Terry probability of i beating j
    p_win = 1.0 / (1.0 + np.exp(-(true_rewards[i] - true_rewards[j])))
    if rng.random() < p_win:
        win_indices.append(i)
        lose_indices.append(j)
    else:
        win_indices.append(j)
        lose_indices.append(i)

win_indices = np.array(win_indices)
lose_indices = np.array(lose_indices)

# Reference policy (uniform baseline before alignment)
pi_ref = np.ones(K) / K
log_pi_ref = np.log(pi_ref)

# Trainable policy parameters (logits θ)
theta = np.zeros(K)
beta = 0.5  # DPO temperature parameter
lr = 0.08

dpo_loss_hist = []
policy_hist = []


def softmax(z):
    ez = np.exp(z - np.max(z))
    return ez / np.sum(ez)


# DPO Training Loop
for epoch in range(1, 151):
    pi_theta = softmax(theta)
    log_pi_theta = np.log(pi_theta + 1e-12)
    policy_hist.append(pi_theta.copy())

    # DPO implicit reward: r_hat(y) = beta * (log pi_theta(y) - log pi_ref(y))
    implicit_reward = beta * (log_pi_theta - log_pi_ref)

    # Margin between winning and losing response
    h = implicit_reward[win_indices] - implicit_reward[lose_indices]
    sigma_h = 1.0 / (1.0 + np.exp(-np.clip(h, -10, 10)))

    # DPO Loss = -log sigma(h)
    loss = -np.mean(np.log(sigma_h + 1e-8))
    dpo_loss_hist.append(loss)

    # Gradient of DPO loss with respect to theta
    # dL/d_theta = - (1 - sigma_h) * beta * (grad_log_pi(win) - grad_log_pi(lose))
    grad = np.zeros(K)
    weights = (1.0 - sigma_h) * beta

    for w_idx, l_idx, weight in zip(win_indices, lose_indices, weights):
        # grad of log_softmax(k) w.r.t theta is e_k - pi_theta
        grad_w = np.zeros(K)
        grad_w[w_idx] += 1.0
        grad_w -= pi_theta

        grad_l = np.zeros(K)
        grad_l[l_idx] += 1.0
        grad_l -= pi_theta

        grad -= weight * (grad_w - grad_l)

    grad /= n_pairs
    theta -= lr * grad

final_pi = softmax(theta)
policy_hist = np.array(policy_hist)

print(f"\nDPO Optimization Results:")
print(f"  Loss: {dpo_loss_hist[0]:.4f} -> {dpo_loss_hist[-1]:.4f}")
print(f"  Reference Policy Probabilities: {pi_ref.round(3)}")
print(f"  DPO Aligned Policy Probabilities: {final_pi.round(3)}")
print(f"  Probability placed on best style #{best_style}: {final_pi[best_style]*100:.1f}%")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# DPO Loss curve
ax[0].plot(dpo_loss_hist, color="#d01884", lw=2)
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("DPO Loss -log σ(Δr)")
ax[0].set_title("DPO Optimization Loss Curve")
ax[0].grid(True, alpha=0.3)

# Policy probability distribution before vs after DPO
x = np.arange(K)
width = 0.35
ax[1].bar(x - width / 2, pi_ref, width, label="Reference Policy (π_ref)", color="#aaaaaa")
ax[1].bar(x + width / 2, final_pi, width, label="Aligned Policy (π_DPO)", color="#d01884")
ax[1].set_xticks(x)
ax[1].set_xticklabels([f"Style {i}\n(True={true_rewards[i]:.1f})" for i in range(K)], fontsize=7)
ax[1].set_ylabel("Probability P(response)")
ax[1].set_title("Policy Shift Under DPO Alignment")
ax[1].legend()
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
