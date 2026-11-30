# title: Columnar Storage & Compression: Parquet vs Row
# family: Storage engines
# level: Intermediate
# summary: Why columnar formats (Parquet, Arrow, ClickHouse) beat row-based stores by 10-100x for data science queries.
# idea: Row stores (CSV, traditional RDBMS) store full rows consecutively: [id, age, city, salary], [id, age, city, salary]... Reading one column requires scanning the whole table off disk. Columnar stores (Parquet, Arrow) store each column in contiguous memory chunks, enabling (1) reading only the requested columns (projection pushdown), (2) high compression via Dictionary and Run-Length Encoding (RLE) on homogenous types, and (3) SIMD-vectorised CPU filtering.
# pros: 10-100x faster analytical aggregation queries | Huge disk savings (5-10x compression) | Fast filter pushdowns
# cons: Slower single-row inserts and point updates | Requires batch writing
# complexity: Column aggregation: O(N) contiguous bytes vs O(N x row_width) scattered
# tags: Parquet, columnar, Arrow, compression, RLE, dictionary encoding, database
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

# Generate a realistic analytics dataset (N=100,000 rows, 6 columns)
rng = np.random.default_rng(42)
N = 100_000

cities = ["New York", "London", "Tokyo", "Berlin", "Singapore", "Sydney"]
devices = ["iOS", "Android", "Web", "MacOS", "Windows"]

data_dict = {
    "user_id": np.arange(N),
    "city": rng.choice(cities, N, p=[0.3, 0.25, 0.15, 0.1, 0.1, 0.1]),
    "device": rng.choice(devices, N),
    "age": rng.integers(18, 70, N),
    "purchases": rng.poisson(3.5, N),
    "revenue": rng.exponential(45.0, N).round(2),
}
df = pd.DataFrame(data_dict)

# 1. Row-Oriented representation (list of dict rows / tuples)
row_store = df.to_dict(orient="records")

# 2. Columnar representation (contiguous arrays) + Dictionary & RLE Encoding
col_store = {
    col: df[col].values for col in df.columns
}


# Dictionary Encoding on 'city'
def dictionary_encode(arr):
    unique_vals, inverse = np.unique(arr, return_inverse=True)
    return unique_vals, inverse.astype(np.uint8)


city_dict, city_encoded = dictionary_encode(df["city"].values)


# Run-Length Encoding (RLE) on sorted categorical data
def run_length_encode(arr):
    sorted_arr = np.sort(arr)
    runs = []
    current_val = sorted_arr[0]
    count = 1
    for val in sorted_arr[1:]:
        if val == current_val:
            count += 1
        else:
            runs.append((current_val, count))
            current_val = val
            count = 1
    runs.append((current_val, count))
    return runs


rle_runs = run_length_encode(df["device"].values)

# Memory comparison
raw_row_mem = sum(len(str(r)) for r in row_store[:1000]) * (N / 1000)
dict_mem = city_dict.nbytes + city_encoded.nbytes
rle_mem = len(rle_runs) * 16  # (val_idx, count) 16 bytes per run
raw_col_mem = sum(df[col].values.nbytes for col in df.columns)

print(f"Dataset with {N:,} rows and {len(df.columns)} columns:")
print(f"  Row-based raw memory estimate : {raw_row_mem / (1024*1024):.2f} MB")
print(f"  Standard Columnar memory      : {raw_col_mem / (1024*1024):.2f} MB")
print(f"  Dictionary encoded 'city'     : {df['city'].values.nbytes/1024:.1f} KB -> {dict_mem/1024:.1f} KB ({(df['city'].values.nbytes/dict_mem):.1f}x compression)")
print(f"  RLE encoded 'device'          : {len(df['device'].values):,} items -> {len(rle_runs)} runs")

# Query Benchmark: Aggregation: "SELECT SUM(revenue), AVG(revenue) WHERE age > 30"
trials = 50

# Row-Store scan
t0 = time.perf_counter()
for _ in range(trials):
    total = 0.0
    cnt = 0
    for r in row_store:
        if r["age"] > 30:
            total += r["revenue"]
            cnt += 1
    avg = total / cnt if cnt else 0
t_row = (time.perf_counter() - t0) / trials

# Columnar vectorised scan (contiguous NumPy memory, CPU SIMD)
t0 = time.perf_counter()
for _ in range(trials):
    mask = col_store["age"] > 30
    total = np.sum(col_store["revenue"][mask])
    avg = total / mask.sum() if mask.any() else 0
t_col = (time.perf_counter() - t0) / trials

speedup = t_row / t_col
print(f"\nAnalytical Query Benchmark:")
print(f"  Row-by-row scan time : {t_row*1000:.2f} ms")
print(f"  Columnar vectorised  : {t_col*1000:.2f} ms")
print(f"  Speedup Factor       : {speedup:.1f}x faster with Columnar layout!")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Query Execution Time comparison
ax[0].bar(["Row-Oriented\nScan (CSV/RDBMS)", "Columnar\nVectorised (Parquet/Arrow)"],
          [t_row * 1000, t_col * 1000], color=["#ea4335", "#34a853"], width=0.5)
ax[0].set_ylabel("Execution Time (milliseconds)")
ax[0].set_title(f"Analytical Query Performance ({speedup:.0f}x Speedup)")
for i, v in enumerate([t_row * 1000, t_col * 1000]):
    ax[0].text(i, v + 0.5, f"{v:.2f} ms", ha="center", fontweight="bold")
ax[0].grid(True, alpha=0.3, axis="y")

# Memory compression comparison
sizes_kb = [df["city"].values.nbytes / 1024, dict_mem / 1024, len(rle_runs) * 16 / 1024]
ax[1].bar(["Raw String\nArray", "Dictionary\nEncoded", "Run-Length\nEncoded (RLE)"],
          sizes_kb, color=["#4285f4", "#fbbc04", "#34a853"], width=0.5)
ax[1].set_ylabel("Memory Footprint (KB)")
ax[1].set_title("Columnar Compression Techniques")
for i, v in enumerate(sizes_kb):
    ax[1].text(i, v + 10, f"{v:.1f} KB", ha="center", fontweight="bold")
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
