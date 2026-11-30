# title: Calculus, Gradients & the Chain Rule
# family: Mathematics
# level: Intermediate
# summary: Derivatives as slopes, numerical vs analytic gradients, and the chain rule behind backpropagation.
# idea: The derivative is the slope of a function; the gradient is the vector of slopes in every direction and points uphill. Machine learning steps downhill along it. The chain rule multiplies local slopes through a composition f(g(x)), which is exactly how backpropagation sends error through layers. Comparing with a finite-difference estimate is the standard way to check a gradient.
# pros: Gives exact direction of steepest change | Gradient checking catches bugs
# cons: Needs a differentiable function | Finite differences are slow and noisy
# tags: derivative, gradient, chain rule, autodiff, backprop
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return np.sin(x) * np.exp(-0.1 * x)


def df(x):  # analytic derivative (product rule)
    return np.cos(x) * np.exp(-0.1 * x) - 0.1 * np.sin(x) * np.exp(-0.1 * x)


x0 = 2.0
print("slope at x=2: analytic", round(float(df(x0)), 6))
hs = 10.0 ** -np.arange(1, 13)
err = [abs((f(x0 + h) - f(x0)) / h - df(x0)) for h in hs]
print("forward-difference error at h=1e-6:", f"{err[5]:.1e}")

# chain rule: L(w) = (sigmoid(w*x) - y)^2 for a single neuron
xv, yv = 1.5, 1.0


def sig(z):
    return 1 / (1 + np.exp(-z))


def loss(w):
    return (sig(w * xv) - yv) ** 2


def grad(w):
    s = sig(w * xv)
    return 2 * (s - yv) * s * (1 - s) * xv  # dL/ds * ds/dz * dz/dw


w = 0.3
num = (loss(w + 1e-6) - loss(w - 1e-6)) / 2e-6
print(f"gradient check: chain rule {grad(w):.8f} vs numeric {num:.8f}")

# gradient descent on a 2-D bowl
def g2(p):
    return p[0] ** 2 + 3 * p[1] ** 2 + p[0] * p[1]


def gg2(p):
    return np.array([2 * p[0] + p[1], 6 * p[1] + p[0]])


p = np.array([3.0, 2.0])
path = [p.copy()]
for _ in range(25):
    p = p - 0.15 * gg2(p)
    path.append(p.copy())
path = np.array(path)
print("descent reached", path[-1].round(4), "loss", round(float(g2(path[-1])), 6))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
xs = np.linspace(0, 10, 300)
ax[0].plot(xs, f(xs), label="f(x)")
ax[0].plot(xs, df(xs), label="f'(x)")
ax[0].plot(xs, f(x0) + df(x0) * (xs - x0), "k--", lw=1, label="tangent at x=2")
ax[0].set_ylim(-1.5, 1.5)
ax[0].legend()
ax[0].set_title("A derivative is a slope")
ax[1].loglog(hs, err, "o-")
ax[1].set(title="Finite-difference error vs step h", xlabel="h", ylabel="|error|")
gx, gy = np.meshgrid(np.linspace(-4, 4, 100), np.linspace(-3, 3, 100))
ax[2].contour(gx, gy, g2([gx, gy]), 20, cmap="viridis")
ax[2].plot(path[:, 0], path[:, 1], "C3o-", ms=3)
ax[2].set_title("Gradient descent follows -gradient")
plt.show()
