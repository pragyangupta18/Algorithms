# title: Quantisation: Shrinking Models to 8 and 4 Bits
# family: Efficient inference
# level: Intermediate
# summary: Store weights as small integers plus a scale, cutting memory 4-8x while keeping accuracy.
# idea: Weights are normally 32-bit floats. Quantisation maps them to integers (int8 has 256 levels, int4 has 16): q = round(w / scale), and w ≈ q · scale. A single scale for the whole tensor is sensitive to outliers; per-channel or per-group scales fix that. Quantisation error adds noise that usually hurts accuracy only slightly until the bit width gets very low.
# pros: 4-8x smaller models | Faster, cheaper inference | Fits on phones and laptops
# cons: Accuracy drops at very low bits | Outlier weights hurt | Needs calibration for activations
# tags: quantisation, int8, int4, per-channel, LLM inference, compression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X, y = X[:600] / 16.0, y[:600]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
Y = np.eye(10)[ytr]

# train a small float32 MLP
W1 = rng.normal(0, 0.2, (64, 48)).astype(np.float32)
b1 = np.zeros(48, np.float32)
W2 = rng.normal(0, 0.2, (48, 10)).astype(np.float32)
b2 = np.zeros(10, np.float32)
for _ in range(150):
    h = np.maximum(0, Xtr @ W1 + b1)
    z = h @ W2 + b2
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    d = (p - Y) / len(Xtr)
    gW2, gb2 = h.T @ d, d.sum(0)
    dh = (d @ W2.T) * (h > 0)
    W1 -= 0.5 * (Xtr.T @ dh)
    b1 -= 0.5 * dh.sum(0)
    W2 -= 0.5 * gW2
    b2 -= 0.5 * gb2


def acc(w1, w2):
    return float((np.argmax(np.maximum(0, Xte @ w1 + b1) @ w2 + b2, 1) == yte).mean())


def quantise(W, bits, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(0, keepdims=True) if per_channel else np.abs(W).max()
    scale = scale / qmax
    q = np.clip(np.round(W / scale), -qmax - 1, qmax)
    return q, scale


base = acc(W1, W2)
print(f"float32 accuracy: {base:.4f}  ({(W1.size + W2.size) * 4 / 1024:.1f} KB)")
bitlist = [8, 6, 4, 3, 2]
tensor, channel = [], []
for bits in bitlist:
    for per, store in ((False, tensor), (True, channel)):
        q1, s1 = quantise(W1, bits, per)
        q2, s2 = quantise(W2, bits, per)
        store.append(acc(q1 * s1, q2 * s2))
    kb = (W1.size + W2.size) * bits / 8 / 1024
    print(f"int{bits}: per-tensor {tensor[-1]:.4f} | per-channel {channel[-1]:.4f} | size {kb:.1f} KB")

# error distribution at 4 bits
q, s = quantise(W1, 4, True)
err = (q * s - W1).ravel()
print(f"4-bit weight error: mean |err| = {np.abs(err).mean():.4f}, weight scale = {np.abs(W1).mean():.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(bitlist, tensor, "o-", label="per-tensor scale")
ax[0].plot(bitlist, channel, "s-", label="per-channel scale")
ax[0].axhline(base, color="k", ls="--", lw=1, label="float32")
ax[0].set(title="Accuracy vs bit width", xlabel="bits", ylabel="test accuracy")
ax[0].invert_xaxis()
ax[0].legend()
ax[1].hist(W1.ravel(), 60, alpha=0.5, label="float weights")
ax[1].hist((quantise(W1, 3)[0] * quantise(W1, 3)[1]).ravel(), 60, alpha=0.6, label="3-bit values")
ax[1].set(title="Weights snap to a few levels", xlabel="weight value")
ax[1].legend()
ax[2].hist(err, 60, color="C3")
ax[2].set(title="4-bit rounding error", xlabel="error")
plt.show()
