# title: Searching & Hashing: Binary Search, Hash Tables, Bloom Filters
# family: Searching
# level: Beginner
# summary: Three ways to find data fast, and why O(log n) and O(1) beat scanning.
# idea: Linear search checks every item (O(n)). Binary search halves a sorted range each step (O(log n)). A hash table maps a key to a bucket with a hash function for O(1) average lookup, with collisions handled by chaining. A Bloom filter answers "maybe present / definitely absent" using several hash functions and a bit array in tiny memory.
# pros: Massive speed-ups over scanning | Bloom filters use very little memory
# cons: Binary search needs sorted data | Hash collisions | Bloom filters have false positives
# complexity: O(n) · O(log n) · O(1)
# tags: binary search, hash table, collision, bloom filter
import hashlib
import numpy as np
import matplotlib.pyplot as plt


def lin(a, x):
    for i, v in enumerate(a):
        if v == x:
            return i, i + 1
    return -1, len(a)


def binary(a, x):
    lo, hi, steps = 0, len(a) - 1, 0
    while lo <= hi:
        steps += 1
        m = (lo + hi) // 2
        if a[m] == x:
            return m, steps
        lo, hi = (m + 1, hi) if a[m] < x else (lo, m - 1)
    return -1, steps


sizes = [10, 100, 1000, 10000, 100000]
rng = np.random.default_rng(0)
L, B = [], []
for n in sizes:
    a = list(range(0, 2 * n, 2))
    xs = rng.choice(a, 200)
    L.append(np.mean([lin(a, x)[1] for x in xs[:20]]))
    B.append(np.mean([binary(a, x)[1] for x in xs]))
print("avg steps  n=100000  linear:", int(L[-1]), " binary:", round(B[-1], 1))


def chain_load(m, keys):
    buckets = [0] * m
    for k in keys:
        buckets[int(hashlib.md5(str(k).encode()).hexdigest(), 16) % m] += 1
    return buckets


loads = chain_load(64, range(200))


class Bloom:
    def __init__(s, m, k):
        s.m, s.k, s.bits = m, k, np.zeros(m, bool)

    def _h(s, x):
        return [int(hashlib.sha256(f"{i}:{x}".encode()).hexdigest(), 16) % s.m for i in range(s.k)]

    def add(s, x):
        s.bits[s._h(x)] = True

    def __contains__(s, x):
        return s.bits[s._h(x)].all()


fp = {}
for m in (500, 1000, 2000, 4000):
    bf = Bloom(m, 4)
    [bf.add(f"in{i}") for i in range(200)]
    fp[m] = np.mean([f"out{i}" in bf for i in range(5000)])
print("Bloom false-positive rate by bit-array size:", {k: round(v, 3) for k, v in fp.items()})
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
ax[0].plot(sizes, L, "o-", label="linear O(n)")
ax[0].plot(sizes, B, "o-", label="binary O(log n)")
ax[0].set(xscale="log", yscale="log", title="Steps to find an item", xlabel="n")
ax[0].legend()
ax[1].bar(range(64), loads, color="#1a73e8")
ax[1].axhline(200 / 64, color="#ea4335", ls="--")
ax[1].set(title="Hash table: 200 keys in 64 buckets (dashed = ideal)", xlabel="bucket")
ax[2].plot(list(fp), list(fp.values()), "o-", color="#34a853")
ax[2].set(
    title="Bloom filter false positives (200 items, k=4)",
    xlabel="bits in array",
    ylabel="false-positive rate",
)
plt.show()
