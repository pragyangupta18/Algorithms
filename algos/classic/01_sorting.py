# title: Sorting Algorithms Compared
# family: Sorting
# level: Beginner
# summary: Bubble, insertion, merge and quick sort, with step counts and measured runtime.
# idea: Bubble and insertion sort are O(n²) but simple. Merge sort splits, sorts and merges for guaranteed O(n log n); quick sort partitions around a pivot for O(n log n) on average. Counting comparisons shows the growth curves; the visual shows how each one moves data.
# pros: Foundational | Shows why complexity matters
# cons: Python timings differ from compiled code
# complexity: O(n²) vs O(n log n)
# tags: bubble sort, merge sort, quicksort, complexity
import time
import numpy as np
import matplotlib.pyplot as plt


def bubble(a):
    a = a[:]
    c = 0
    for i in range(len(a)):
        for j in range(len(a) - 1 - i):
            c += 1
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
    return a, c


def insertion(a):
    a = a[:]
    c = 0
    for i in range(1, len(a)):
        k = a[i]
        j = i - 1
        while j >= 0:
            c += 1
            if a[j] <= k:
                break
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = k
    return a, c


def merge_sort(a):
    if len(a) <= 1:
        return a, 0
    (l, c1), (r, c2) = merge_sort(a[: len(a) // 2]), merge_sort(a[len(a) // 2 :])
    out, c, i, j = [], c1 + c2, 0, 0
    while i < len(l) and j < len(r):
        c += 1
        if l[i] <= r[j]:
            out.append(l[i])
            i += 1
        else:
            out.append(r[j])
            j += 1
    return out + l[i:] + r[j:], c


def quick(a):
    if len(a) <= 1:
        return a, 0
    p = a[len(a) // 2]
    lo = [x for x in a if x < p]
    mid = [x for x in a if x == p]
    hi = [x for x in a if x > p]
    (l, c1), (h, c2) = quick(lo), quick(hi)
    return l + mid + h, c1 + c2 + len(a)


algos = {"Bubble": bubble, "Insertion": insertion, "Merge": merge_sort, "Quick": quick}
rng = np.random.default_rng(0)
sizes = [50, 100, 200, 400, 800]
comps = {k: [] for k in algos}
times = {k: [] for k in algos}
for n in sizes:
    data = list(rng.integers(0, 10000, n))
    for k, f in algos.items():
        t = time.perf_counter()
        out, c = f(data)
        times[k].append(time.perf_counter() - t)
        comps[k].append(c)
        assert out == sorted(data)
for k in algos:
    print(f"{k:10s} comparisons for n=800: {comps[k][-1]:>8,}   time {times[k][-1] * 1000:7.2f} ms")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
for k in algos:
    ax[0].plot(sizes, comps[k], "o-", label=k)
    ax[1].plot(sizes, np.array(times[k]) * 1000, "o-", label=k)
ax[0].set(title="Comparisons", xlabel="n", yscale="log")
ax[0].legend()
ax[1].set(title="Runtime (ms)", xlabel="n", yscale="log")
arr = list(rng.permutation(60))
state = arr[:]
snap = [state[:]]
for i in range(1, len(state)):
    k = state[i]
    j = i - 1
    while j >= 0 and state[j] > k:
        state[j + 1] = state[j]
        j -= 1
    state[j + 1] = k
    if i % 6 == 0:
        snap.append(state[:])
ax[2].imshow(np.array(snap), aspect="auto", cmap="viridis")
ax[2].set(title="Insertion sort: array after every 6 steps", xlabel="position", ylabel="snapshot")
ax[2].grid(False)
plt.show()
