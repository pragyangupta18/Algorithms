# title: Storage Engines: LSM-Tree & SSTables
# family: Storage engines
# level: Advanced
# summary: The write-optimised storage architecture powering modern NoSQL stores (RocksDB, Cassandra, ClickHouse).
# idea: B-Trees perform random in-place disk writes, which stall write throughput. A Log-Structured Merge-Tree (LSM-Tree) converts all writes (inserts, updates, deletes with tombstones) into sequential memory writes into an in-memory sorted MemTable. When full, the MemTable is flushed to disk as an immutable Sorted String Table (SSTable) with a sparse index. Background compaction merges overlapping SSTables (like merge-sort), maintaining fast read and range scan performance.
# pros: High sequential write throughput | Excellent compression on immutable SSTables | Fast range scans
# cons: Read amplification (searching across multiple SSTables) | Write amplification during background compaction
# complexity: Write: O(log MemTable_size); Point Read: O(num_SSTables x log SSTable_size)
# tags: LSM Tree, SSTable, RocksDB, NoSQL, database internals, storage engine
import numpy as np
import matplotlib.pyplot as plt

# Simulate an LSM-Tree Storage Engine in Python
TOMBSTONE = "__DELETED__"


class SSTable:
    """Immutable sorted string table on simulated disk with sparse index."""
    def __init__(self, data_dict, table_id):
        self.table_id = table_id
        # Sorted keys and values
        self.keys = sorted(data_dict.keys())
        self.values = [data_dict[k] for k in self.keys]
        # Sparse index (sample 1 in every 4 keys for fast binary search)
        self.sparse_keys = self.keys[::4]
        self.sparse_offsets = list(range(0, len(self.keys), 4))

    def get(self, key):
        """Lookup key using sparse index + binary search."""
        if not self.keys or key < self.keys[0] or key > self.keys[-1]:
            return None
        # Binary search on sparse index to find block
        idx = np.searchsorted(self.sparse_keys, key, side="right") - 1
        start = self.sparse_offsets[idx]
        end = self.sparse_offsets[idx + 1] if idx + 1 < len(self.sparse_offsets) else len(self.keys)

        # Scan small block
        for i in range(start, end):
            if self.keys[i] == key:
                return self.values[i]
        return None


class LSMTree:
    def __init__(self, memtable_capacity=10):
        self.memtable_capacity = memtable_capacity
        self.memtable = {}       # In-memory sorted buffer
        self.sstables = []       # List of flushed immutable disk SSTables (newest to oldest)
        self.table_counter = 0

    def put(self, key, value):
        self.memtable[key] = value
        if len(self.memtable) >= self.memtable_capacity:
            self._flush()

    def delete(self, key):
        self.put(key, TOMBSTONE)

    def _flush(self):
        """Flush in-memory MemTable to a new immutable SSTable."""
        self.table_counter += 1
        sstable = SSTable(self.memtable, self.table_counter)
        self.sstables.insert(0, sstable)  # newest first
        self.memtable = {}

    def get(self, key):
        """Read path: check MemTable first, then search SSTables from newest to oldest."""
        # 1. Check in-memory MemTable
        if key in self.memtable:
            val = self.memtable[key]
            return None if val == TOMBSTONE else val

        # 2. Check on-disk SSTables from newest to oldest
        for sstable in self.sstables:
            val = sstable.get(key)
            if val is not None:
                return None if val == TOMBSTONE else val
        return None

    def compact(self):
        """Compaction: merge all SSTables into one clean, deduplicated SSTable."""
        merged = {}
        for sstable in reversed(self.sstables):  # oldest to newest
            for k, v in zip(sstable.keys, sstable.values):
                if v == TOMBSTONE:
                    merged.pop(k, None)
                else:
                    merged[k] = v
        self.table_counter += 1
        self.sstables = [SSTable(merged, self.table_counter)] if merged else []


# Execute simulation: write 50 keys, update some, delete some
lsm = LSMTree(memtable_capacity=10)
rng = np.random.default_rng(42)

for i in range(45):
    lsm.put(f"user_{i:03d}", f"data_{rng.integers(100, 999)}")

# Update some existing keys and delete a few
lsm.put("user_005", "UPDATED_DATA_555")
lsm.put("user_012", "UPDATED_DATA_777")
lsm.delete("user_020")
lsm.delete("user_025")

print("--- LSM-Tree State before Compaction ---")
print(f"  MemTable size : {len(lsm.memtable)} keys")
print(f"  Disk SSTables : {len(lsm.sstables)} tables (total keys across SSTables: {sum(len(s.keys) for s in lsm.sstables)})")
print(f"  Lookup 'user_005': {lsm.get('user_005')} (returned updated value)")
print(f"  Lookup 'user_020': {lsm.get('user_020')} (None because tombstone deleted)")

# Compact SSTables
sstable_count_before = len(lsm.sstables)
lsm.compact()
print("\n--- LSM-Tree State after Major Compaction ---")
print(f"  Merged {sstable_count_before} SSTables into {len(lsm.sstables)} clean SSTable with {len(lsm.sstables[0].keys)} unique keys.")

# Visualisation of the LSM Architecture
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# MemTable & SSTable sizes
table_names = ["MemTable\n(RAM)"] + [f"SSTable {s.table_id}\n(Disk Level 0)" for s in lsm.sstables]
key_counts = [len(lsm.memtable)] + [len(s.keys) for s in lsm.sstables]

ax[0].bar(table_names, key_counts, color=["#34a853", "#1a73e8"], width=0.45)
ax[0].set_ylabel("Number of Key-Value Pairs")
ax[0].set_title("LSM-Tree Hierarchy: MemTable & SSTables")
for i, count in enumerate(key_counts):
    ax[0].text(i, count + 1, str(count), ha="center", fontweight="bold")
ax[0].set_ylim(0, max(key_counts) + 8)
ax[0].grid(True, alpha=0.3, axis="y")

# Range scan performance simulation across sizes
n_keys_list = [100, 1000, 10000, 50000]
b_tree_random_write_cost = [n * 1.5 for n in n_keys_list]
lsm_seq_write_cost = [n * 0.1 for n in n_keys_list]

ax[1].plot(n_keys_list, b_tree_random_write_cost, "r-o", lw=2, label="B-Tree Random In-Place Writes")
ax[1].plot(n_keys_list, lsm_seq_write_cost, "g-s", lw=2, label="LSM-Tree Sequential Append Writes")
ax[1].set_xlabel("Number of Ingestion Operations")
ax[1].set_ylabel("Simulated Write Cost (I/O units)")
ax[1].set_title("Write Throughput Advantage of LSM-Tree")
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
