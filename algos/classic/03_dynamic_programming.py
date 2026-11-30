# title: Dynamic Programming: Knapsack, LCS & Edit Distance
# family: Dynamic programming
# level: Intermediate
# summary: Break a problem into overlapping sub-problems and fill a table, shown as heat-maps.
# idea: When a problem's sub-problems repeat, store their answers instead of recomputing. Knapsack picks items under a weight limit to maximise value; Longest Common Subsequence aligns two strings; Edit distance counts the minimum insert/delete/replace operations between them. Backtracking through the table recovers the solution.
# pros: Turns exponential recursion into polynomial time
# cons: Table memory | Needs optimal substructure
# complexity: Knapsack O(nW) · LCS/edit O(mn)
# tags: DP, knapsack, LCS, Levenshtein, memoisation
import numpy as np
import matplotlib.pyplot as plt

w = [12, 7, 11, 8, 9]
v = [24, 13, 23, 15, 16]
cap = 26
n = len(w)
T = np.zeros((n + 1, cap + 1), int)
for i in range(1, n + 1):
    for c in range(cap + 1):
        T[i, c] = T[i - 1, c]
        if w[i - 1] <= c:
            T[i, c] = max(T[i, c], T[i - 1, c - w[i - 1]] + v[i - 1])
chosen, c = [], cap
for i in range(n, 0, -1):
    if T[i, c] != T[i - 1, c]:
        chosen.append(i - 1)
        c -= w[i - 1]
print(
    f"knapsack: best value {T[n, cap]} using items {sorted(chosen)} (weights {[w[i] for i in sorted(chosen)]})"
)


def edit(a, b):
    D = np.zeros((len(a) + 1, len(b) + 1), int)
    D[:, 0] = range(len(a) + 1)
    D[0] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(
                D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1])
            )
    return D


def lcs(a, b):
    L = np.zeros((len(a) + 1, len(b) + 1), int)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            L[i, j] = L[i - 1, j - 1] + 1 if a[i - 1] == b[j - 1] else max(L[i - 1, j], L[i, j - 1])
    i, j, s = len(a), len(b), ""
    while i and j:
        if a[i - 1] == b[j - 1]:
            s = a[i - 1] + s
            i -= 1
            j -= 1
        elif L[i - 1, j] >= L[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return L, s


a, b = "INTENTION", "EXECUTION"
D = edit(a, b)
L, sub = lcs("AGGTAB", "GXTXAYB")
print(f"edit distance({a}, {b}) = {D[-1, -1]}   |   LCS of AGGTAB and GXTXAYB = {sub!r}")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].imshow(T, cmap="Blues", aspect="auto")
ax[0].set(
    title=f"Knapsack table (answer {T[n, cap]})", xlabel="capacity", ylabel="items considered"
)
ax[0].grid(False)
for mat, a_, t, r, cc in [
    (D, ax[1], "Edit distance table", a, b),
    (L, ax[2], f"LCS table → {sub!r}", "AGGTAB", "GXTXAYB"),
]:
    a_.imshow(mat, cmap="YlOrRd")
    a_.grid(False)
    a_.set(title=t, xticks=range(1, len(cc) + 1), yticks=range(1, len(r) + 1))
    a_.set_xticklabels(list(cc))
    a_.set_yticklabels(list(r))
    for (i, j), val in np.ndenumerate(mat):
        a_.text(j, i, val, ha="center", va="center", fontsize=7)
plt.tight_layout()
plt.show()
