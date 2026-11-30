# title: Probabilistic Data Structures: Bloom Filter & Count-Min Sketch
# family: Streaming algorithms
# level: Intermediate
# summary: Test set membership and estimate streaming frequencies in constant memory with bounded error.
# idea: A Bloom filter tests whether an element is in a set using an m-bit array and k independent hash functions. When adding an element x, bits at h_1(x)...h_k(x) are set to 1. When querying, if any bit is 0, x is definitely NOT in the set (zero false negatives). If all bits are 1, x is probably in the set (tunable false positive probability p ≈ (1 - e^(-kn/m))^k). A Count-Min sketch extends this to track item frequencies in infinite data streams.
# pros: Tiny constant memory footprint | O(k) lookups independent of dataset size | Crucial for databases & web caches
# cons: False positives possible | Standard Bloom filters do not support deletion (need Counting Bloom filter)
# complexity: Add and Query: O(k) hash computations
# tags: Bloom filter, Count-Min sketch, streaming, hashing, probabilistic, database
import numpy as np
import matplotlib.pyplot as plt
import zlib


# 1. Bloom Filter implementation
class BloomFilter:
    def __init__(self, size_bits=1000, num_hashes=4):
        self.size = size_bits
        self.k = num_hashes
        self.bit_array = np.zeros(self.size, dtype=bool)

    def _hashes(self, item_str):
        # Generate k hash locations using double hashing: h_i(x) = (h1 + i * h2) % m
        b = item_str.encode("utf-8")
        h1 = zlib.crc32(b)
        h2 = zlib.adler32(b)
        return [(h1 + i * h2) % self.size for i in range(self.k)]

    def add(self, item_str):
        for idx in self._hashes(item_str):
            self.bit_array[idx] = True

    def contains(self, item_str):
        for idx in self._hashes(item_str):
            if not self.bit_array[idx]:
                return False
        return True


# Test false positive rate as load factor increases
n_items = 200
size_bits = 1200
k_hashes = 4

bf = BloomFilter(size_bits=size_bits, num_hashes=k_hashes)
train_items = [f"item_inserted_{i}" for i in range(n_items)]
for item in train_items:
    bf.add(item)

# Check all inserted items (must have 0% False Negatives)
fn_count = sum(not bf.contains(item) for item in train_items)

# Check unseen items for False Positives
unseen_items = [f"unseen_random_{i}" for i in range(1000)]
fp_count = sum(bf.contains(item) for item in unseen_items)
empirical_fpr = fp_count / len(unseen_items)

# Theoretical false positive rate: (1 - e^(-k*n/m))^k
theoretical_fpr = (1.0 - np.exp(-k_hashes * n_items / size_bits)) ** k_hashes

print(f"Bloom Filter ({size_bits} bits, {k_hashes} hashes, {n_items} inserted items):")
print(f"  False Negatives  : {fn_count} (guaranteed 0)")
print(f"  False Positives  : {fp_count}/{len(unseen_items)} ({empirical_fpr*100:.2f}%)")
print(f"  Theoretical FPR  : {theoretical_fpr*100:.2f}%")


# 2. Count-Min Sketch (frequency estimation for streaming data)
class CountMinSketch:
    def __init__(self, width=200, depth=4):
        self.w = width
        self.d = depth
        self.table = np.zeros((self.d, self.w), dtype=int)

    def add(self, item_str, count=1):
        b = item_str.encode("utf-8")
        h1, h2 = zlib.crc32(b), zlib.adler32(b)
        for row in range(self.d):
            col = (h1 + row * h2) % self.w
            self.table[row, col] += count

    def estimate(self, item_str):
        b = item_str.encode("utf-8")
        h1, h2 = zlib.crc32(b), zlib.adler32(b)
        vals = [self.table[row, (h1 + row * h2) % self.w] for row in range(self.d)]
        return min(vals)


# Stream simulation with Zipfian heavy-hitter distribution
rng = np.random.default_rng(42)
cms = CountMinSketch(width=100, depth=4)
stream_items = [f"word_{i}" for i in range(1, 50)]
# frequency follows power law (word_1 is frequent, word_49 is rare)
true_counts = {}
for idx, word in enumerate(stream_items, 1):
    freq = int(1000 / (idx ** 1.2))
    true_counts[word] = freq
    cms.add(word, freq)

errors = []
for word, true_c in true_counts.items():
    est_c = cms.estimate(word)
    errors.append(abs(est_c - true_c))

print(f"Count-Min Sketch (width 100 x depth 4):")
print(f"  Top item true count: {true_counts['word_1']} -> estimated: {cms.estimate('word_1')}")
print(f"  Mean absolute error across all {len(stream_items)} stream items: {np.mean(errors):.2f}")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Theoretical vs empirical FPR curve
m_over_n = np.linspace(2, 20, 100)
for k_val in [2, 4, 7]:
    p_theory = (1.0 - np.exp(-k_val / m_over_n)) ** k_val
    ax[0].plot(m_over_n, p_theory * 100, label=f"{k_val} Hash functions", lw=1.8)

ax[0].scatter([size_bits / n_items], [empirical_fpr * 100], color="#d93025", s=90, zorder=5, label="Current Test")
ax[0].set_xlabel("Bits per item (m / n)")
ax[0].set_ylabel("False Positive Rate (%)")
ax[0].set_title("Bloom Filter False Positive Trade-off")
ax[0].set_ylim(-1, 50)
ax[0].legend()
ax[0].grid(True, alpha=0.3)

# Count-Min Sketch: True vs Estimated Frequency
top_15_words = stream_items[:15]
true_vals = [true_counts[w] for w in top_15_words]
est_vals = [cms.estimate(w) for w in top_15_words]

x = np.arange(len(top_15_words))
w_bar = 0.35
ax[1].bar(x - w_bar / 2, true_vals, w_bar, label="True Frequency", color="#1a73e8")
ax[1].bar(x + w_bar / 2, est_vals, w_bar, label="Count-Min Estimate", color="#ea4335", alpha=0.8)
ax[1].set_xticks(x)
ax[1].set_xticklabels(top_15_words, rotation=45, fontsize=8)
ax[1].set_ylabel("Stream Occurrences")
ax[1].set_title("Count-Min Sketch Heavy Hitter Tracking")
ax[1].legend()
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
