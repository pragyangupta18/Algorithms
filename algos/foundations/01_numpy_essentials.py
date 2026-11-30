# title: NumPy Essentials
# family: Python for data
# level: Beginner
# summary: Arrays, broadcasting, vectorisation and slicing: the tool every ML library is built on.
# idea: A NumPy array stores numbers in one contiguous block, so whole-array operations run in compiled code instead of a Python loop. Broadcasting lets arrays of different shapes combine without copying (a column plus a row gives a grid). Replacing loops with vectorised expressions is usually the single biggest speed-up in data code.
# pros: 10-100x faster than Python loops | Concise maths-like syntax | Foundation of pandas, scikit-learn, PyTorch
# cons: Whole arrays must fit in memory | Shape errors are easy to make
# complexity: O(n) per element-wise operation
# tags: ndarray, broadcasting, vectorisation, slicing
import time
import numpy as np
import matplotlib.pyplot as plt

# 1. creating and inspecting arrays
a = np.arange(12).reshape(3, 4)
print("array:\n", a)
print("shape", a.shape, "| dtype", a.dtype, "| ndim", a.ndim)

# 2. slicing, boolean masks and fancy indexing
print("row 1:", a[1], "| column 2:", a[:, 2], "| every 2nd of last row:", a[-1, ::2])
print("elements > 6:", a[a > 6])

# 3. broadcasting: (3,1) column + (1,4) row -> (3,4) grid with no loop
col = np.array([[0], [10], [20]])
row = np.array([0, 1, 2, 3])
print("broadcast:\n", col + row)

# 4. reductions along an axis
print("column sums:", a.sum(axis=0), "| row means:", a.mean(axis=1))

# 5. vectorised vs loop: sum of squares
sizes = [1_000, 10_000, 100_000, 300_000]
t_loop, t_vec = [], []
for n in sizes:
    x = np.random.default_rng(0).normal(size=n)
    t0 = time.perf_counter()
    s = 0.0
    for v in x:
        s += v * v
    t_loop.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    s2 = float(x @ x)
    t_vec.append(max(time.perf_counter() - t0, 1e-7))
    assert abs(s - s2) < 1e-6 * max(1, abs(s2))
print(f"n=300000: loop {t_loop[-1]*1000:.1f} ms, vectorised {t_vec[-1]*1000:.3f} ms, "
      f"speed-up {t_loop[-1]/t_vec[-1]:.0f}x")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].imshow(col + row, cmap="viridis")
for (i, j), v in np.ndenumerate(col + row):
    ax[0].text(j, i, v, ha="center", va="center", color="w")
ax[0].set_title("Broadcasting: column + row")
ax[1].imshow(a, cmap="Blues")
ax[1].add_patch(plt.Rectangle((1.5, -0.5), 1, 3, fill=False, ec="C3", lw=3))
ax[1].set_title("a[:, 2] selects a column")
ax[2].loglog(sizes, t_loop, "o-", label="Python loop")
ax[2].loglog(sizes, t_vec, "o-", label="NumPy")
ax[2].set(title="Vectorisation speed-up", xlabel="array size", ylabel="seconds")
ax[2].legend()
plt.show()
