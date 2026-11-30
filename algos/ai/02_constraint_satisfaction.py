# title: Constraint Satisfaction: Sudoku & Map Colouring
# family: Constraint solving
# level: Intermediate
# summary: Solve puzzles by choosing values for variables under constraints, with backtracking and constraint propagation.
# idea: A CSP has variables, domains and constraints (Sudoku cells must differ from their row, column and box). Plain backtracking tries values and undoes mistakes. Smarter solvers pick the most constrained variable first (MRV heuristic) and propagate: when a value is chosen it is removed from its neighbours' domains (forward checking), which exposes dead ends early. The same ideas schedule exams, assign frequencies and configure products.
# pros: General framework for many problems | Heuristics give huge speed-ups
# cons: NP-hard in general | Needs good variable ordering
# complexity: Exponential worst case; heuristics make typical puzzles near-instant
# tags: CSP, backtracking, forward checking, MRV, sudoku, graph colouring
import numpy as np
import matplotlib.pyplot as plt

puzzle = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)
grid0 = [int(c) for c in puzzle]
peers = []
for i in range(81):
    r, c = divmod(i, 9)
    s = {j for j in range(81) if j // 9 == r or j % 9 == c or (j // 27 == r // 3 and (j % 9) // 3 == c // 3)}
    peers.append(sorted(s - {i}))


def solve_naive(grid):
    """Plain backtracking: fixed cell order, check conflicts only when placing."""
    g, steps = list(grid), [0]

    def rec(pos):
        while pos < 81 and g[pos]:
            pos += 1
        if pos == 81:
            return True
        steps[0] += 1
        for v in range(1, 10):
            if all(g[p] != v for p in peers[pos]):
                g[pos] = v
                if rec(pos + 1):
                    return True
                g[pos] = 0
        return False

    return (g if rec(0) else None), steps[0]


def solve_smart(grid):
    """Backtracking + MRV (most constrained cell first) + forward checking."""
    g, steps = list(grid), [0]
    dom = [set(range(1, 10)) for _ in range(81)]

    def assign(i, v, dom):
        """Place v in cell i; remove it from peers' domains. False on a dead end."""
        g[i] = v
        dom[i] = {v}
        for p in peers[i]:
            if not g[p]:
                dom[p].discard(v)
                if not dom[p]:
                    return False
        return True

    for i in range(81):
        if grid[i]:
            g[i] = 0
            if not assign(i, grid[i], dom):
                return None, 0

    def rec(dom):
        steps[0] += 1
        free = [i for i in range(81) if not g[i]]
        if not free:
            return True
        i = min(free, key=lambda k: len(dom[k]))  # MRV
        for v in sorted(dom[i]):
            saved = [set(d) for d in dom]
            if assign(i, v, dom) and rec(dom):
                return True
            g[i] = 0
            dom[:] = saved
        return False

    return (g if rec(dom) else None), steps[0]


def valid(g):
    units = [[r * 9 + c for c in range(9)] for r in range(9)] + [[r * 9 + c for r in range(9)] for c in range(9)]
    units += [[(br * 3 + i) * 9 + bc * 3 + j for i in range(3) for j in range(3)] for br in range(3) for bc in range(3)]
    return all(sorted(g[i] for i in u) == list(range(1, 10)) for u in units)


hard = [int(c) for c in "000000907000420180000705026100904000050000040000507009920108000034059000507000000"]
for name, puz in (("easy", grid0), ("harder", hard)):
    sn, n_naive = solve_naive(puz)
    ss, n_smart = solve_smart(puz)
    print(f"{name:6s}: naive backtracking {n_naive:6d} steps | MRV + forward checking {n_smart:4d} steps | valid: {valid(sn) and valid(ss)}")
    if name == "easy":
        solved = np.array(ss).reshape(9, 9)
        steps_cmp = [n_naive, n_smart]

# map colouring (Australia) with the same machinery
regions = ["WA", "NT", "SA", "Q", "NSW", "V", "T"]
adj = {"WA": ["NT", "SA"], "NT": ["WA", "SA", "Q"], "SA": ["WA", "NT", "Q", "NSW", "V"], "Q": ["NT", "SA", "NSW"],
       "NSW": ["Q", "SA", "V"], "V": ["SA", "NSW"], "T": []}


def colour(assign):
    if len(assign) == len(regions):
        return assign
    r = next(x for x in regions if x not in assign)
    for c in range(3):
        if all(assign.get(n) != c for n in adj[r]):
            res = colour({**assign, r: c})
            if res:
                return res
    return None


col = colour({})
print("map colouring:", {r: ["red", "green", "blue"][c] for r, c in col.items()})

fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
given = np.array(grid0).reshape(9, 9)
ax[0].imshow(np.zeros((9, 9)), cmap="Greys", vmax=1)
for r in range(9):
    for c in range(9):
        ax[0].text(c, r, solved[r, c], ha="center", va="center", fontsize=14,
                   color="C3" if given[r, c] == 0 else "k", fontweight="bold" if given[r, c] else "normal")
for k in range(10):
    ax[0].axhline(k - 0.5, color="k", lw=2 if k % 3 == 0 else 0.5)
    ax[0].axvline(k - 0.5, color="k", lw=2 if k % 3 == 0 else 0.5)
ax[0].set(title=f"Solved Sudoku (red = found; {steps_cmp[1]} vs {steps_cmp[0]} steps naive)", xticks=[], yticks=[])
ax[0].grid(False)
pos = {"WA": (0, 1), "NT": (1.5, 2), "SA": (1.5, 1), "Q": (3, 2), "NSW": (3, 1), "V": (2.5, 0), "T": (3.2, -0.8)}
for r, ns in adj.items():
    for n in ns:
        ax[1].plot(*zip(pos[r], pos[n]), "k-", lw=1, zorder=1)
for r in regions:
    ax[1].scatter(*pos[r], s=1100, c=["#d93025", "#188038", "#1a73e8"][col[r]], zorder=2)
    ax[1].text(*pos[r], r, ha="center", va="center", color="w", fontweight="bold", zorder=3)
ax[1].set(title="3-colouring of Australia", xticks=[], yticks=[])
ax[1].grid(False)
plt.show()
