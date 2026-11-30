# title: Policy Gradient (REINFORCE) & Deep Q-Network
# family: Deep RL
# level: Advanced
# summary: Learn a neural policy directly, and compare with a value network, balancing a pole.
# idea: REINFORCE nudges the policy's parameters in the direction of ∇log π(a|s)·G, so actions followed by high returns become more likely. A DQN instead fits a neural Q(s,a) with experience replay and a target network. Both are shown on a self-written cart-pole simulator.
# pros: Works with continuous states | Policy gradient handles stochastic policies
# cons: High variance (REINFORCE) | Unstable (DQN) | Sample hungry
# tags: REINFORCE, DQN, replay buffer, cart-pole
import numpy as np
import matplotlib.pyplot as plt


class CartPole:
    def reset(self, rng):
        self.s = rng.uniform(-0.05, 0.05, 4)
        self.t = 0
        return self.s.copy()

    def step(self, a):
        x, xd, th, thd = self.s
        f = 10.0 if a else -10.0
        c, s_ = np.cos(th), np.sin(th)
        tmp = (f + 0.05 * thd**2 * s_) / 1.1
        thacc = (9.8 * s_ - c * tmp) / (0.5 * (4 / 3 - 0.1 * c**2 / 1.1))
        xacc = tmp - 0.05 * thacc * c / 1.1
        self.s = np.array([x + 0.02 * xd, xd + 0.02 * xacc, th + 0.02 * thd, thd + 0.02 * thacc])
        self.t += 1
        done = abs(self.s[0]) > 2.4 or abs(self.s[2]) > 0.21 or self.t >= 200
        return self.s.copy(), 1.0, done


rng = np.random.default_rng(0)
env = CartPole()
# ---------------- REINFORCE with a linear-softmax policy + baseline
theta = np.zeros((4, 2))
scale = np.array([1, 1, 3, 1.0])
rets_pg = []
for ep in range(400):
    s = env.reset(rng)
    S, A, Rw = [], [], []
    while True:
        z = (s * scale) @ theta
        p = np.exp(z - z.max())
        p /= p.sum()
        a = rng.choice(2, p=p)
        S.append(s * scale)
        A.append(a)
        s, r, done = env.step(a)
        Rw.append(r)
        if done:
            break
    G = np.cumsum(Rw[::-1])[::-1] * 0.99**0
    G = np.array([sum(0.99**k * Rw[t + k] for k in range(len(Rw) - t)) for t in range(len(Rw))])
    G = (G - G.mean()) / (G.std() + 1e-8)
    for s_, a, g in zip(S, A, G):
        z = s_ @ theta
        p = np.exp(z - z.max())
        p /= p.sum()
        gl = -np.outer(s_, p)
        gl[:, a] += s_
        theta += 0.02 * g * gl
    rets_pg.append(len(Rw))
# ---------------- DQN with a 1-hidden-layer network, replay buffer, target network
H = 32
W1 = rng.normal(0, 0.3, (4, H))
b1 = np.zeros(H)
W2 = rng.normal(0, 0.3, (H, 2))
b2 = np.zeros(2)
T = [p.copy() for p in (W1, b1, W2, b2)]
buf = []
rets_dq = []


def qnet(s, P):
    h = np.maximum(0, s @ P[0] + P[1])
    return h, h @ P[2] + P[3]


for ep in range(300):
    s = env.reset(rng)
    eps = max(0.05, 1 - ep / 150)
    n = 0
    while True:
        a = rng.integers(2) if rng.random() < eps else qnet(s, (W1, b1, W2, b2))[1].argmax()
        ns, r, done = env.step(a)
        n += 1
        buf.append((s, a, r if not done or n >= 200 else -1.0, ns, done and n < 200))
        buf = buf[-5000:]
        s = ns
        if len(buf) > 200:
            idx = rng.choice(len(buf), 64)
            S_, A_, R_, NS, D_ = map(np.array, zip(*[buf[i] for i in idx]))
            y = R_ + 0.99 * (1 - D_) * qnet(NS, T)[1].max(1)
            h, q = qnet(S_, (W1, b1, W2, b2))
            dq = np.zeros_like(q)
            dq[range(64), A_] = (q[range(64), A_] - y) / 64
            dh = (dq @ W2.T) * (h > 0)
            for p, g in ((W1, S_.T @ dh), (b1, dh.sum(0)), (W2, h.T @ dq), (b2, dq.sum(0))):
                p -= 0.01 * np.clip(g, -5, 5)
        if done:
            break
    rets_dq.append(n)
    if ep % 5 == 0:
        T = [p.copy() for p in (W1, b1, W2, b2)]
sm = lambda x, k=15: np.convolve(x, np.ones(k) / k, "valid")
print(
    f"REINFORCE last-50 mean steps: {np.mean(rets_pg[-50:]):.0f} | DQN last-50 mean steps: {np.mean(rets_dq[-50:]):.0f}  (max 200)"
)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(sm(rets_pg))
ax[0].set(title="REINFORCE: steps balanced", xlabel="episode", ylim=(0, 210))
ax[1].plot(sm(rets_dq), color="#ea4335")
ax[1].set(title="DQN: steps balanced", xlabel="episode", ylim=(0, 210))
plt.show()
