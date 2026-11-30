# title: Propositional Logic & the DPLL SAT Solver
# family: Logic & reasoning
# level: Advanced
# summary: Decide whether a logical formula can be true, using unit propagation and backtracking; solve N-Queens as SAT.
# idea: SAT asks: is there a True/False assignment that satisfies a formula in conjunctive normal form (an AND of ORs)? DPLL picks a variable, tries both values and backtracks, but first applies unit propagation: a clause with one unassigned literal forces that literal. Many planning, verification and scheduling problems are encoded as SAT. Here N-Queens is written as clauses (one queen per row, no two attacking) and solved.
# pros: Encodes many hard problems | Modern CDCL solvers handle millions of clauses
# cons: NP-complete: worst case exponential | Encoding can be large
# complexity: Exponential worst case
# tags: SAT, DPLL, CNF, unit propagation, logic, N-Queens
import itertools
import time
import numpy as np
import matplotlib.pyplot as plt


def dpll(clauses, assign=None, stats=None):
    assign = dict(assign or {})
    stats = stats if stats is not None else {"calls": 0, "props": 0}
    stats["calls"] += 1
    while True:  # unit propagation
        unit = None
        new = []
        for cl in clauses:
            if any(assign.get(abs(l)) == (l > 0) for l in cl):
                continue  # clause already satisfied
            rest = [l for l in cl if abs(l) not in assign]
            if not rest:
                return None, stats  # conflict
            if len(rest) == 1:
                unit = rest[0]
            new.append(rest)
        clauses_now = new
        if unit is None:
            break
        assign[abs(unit)] = unit > 0
        stats["props"] += 1
        clauses = clauses_now
    if not clauses_now:
        return assign, stats
    var = abs(clauses_now[0][0])
    for val in (True, False):
        res, _ = dpll(clauses_now, {**assign, var: val}, stats)
        if res is not None:
            return res, stats
    return None, stats


# a tiny formula first: (a or b) and (not a or c) and (not b or not c) and (a or not c)
f = [[1, 2], [-1, 3], [-2, -3], [1, -3]]
sol, st = dpll(f)
print("tiny formula satisfiable:", sol is not None, "| assignment:", {("a", "b", "c")[k - 1]: v for k, v in sorted(sol.items())})
unsat = [[1], [-1]]
print("(x) and (not x) satisfiable:", dpll(unsat)[0] is not None)


def queens_cnf(n):
    v = lambda r, c: r * n + c + 1
    cl = [[v(r, c) for c in range(n)] for r in range(n)]  # at least one queen per row
    for (r1, c1), (r2, c2) in itertools.combinations(itertools.product(range(n), range(n)), 2):
        if r1 == r2 or c1 == c2 or abs(r1 - r2) == abs(c1 - c2):
            cl.append([-v(r1, c1), -v(r2, c2)])  # two queens may not attack
    return cl


times, calls, sizes = [], [], []
board = None
for n in range(4, 9):
    cnf = queens_cnf(n)
    t0 = time.perf_counter()
    sol, st = dpll(cnf)
    times.append(time.perf_counter() - t0)
    calls.append(st["calls"])
    sizes.append(len(cnf))
    ok = sol is not None
    q = [(r, c) for r in range(n) for c in range(n) if ok and sol.get(r * n + c + 1)]
    safe = ok and len(q) == n and all(a[0] != b[0] and a[1] != b[1] and abs(a[0]-b[0]) != abs(a[1]-b[1]) for a, b in itertools.combinations(q, 2))
    print(f"{n}-Queens: {len(cnf):4d} clauses, {st['calls']:5d} DPLL calls, {st['props']:6d} propagations, valid solution: {safe}")
    if n == 8:
        board = q

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
img = np.add.outer(np.arange(8), np.arange(8)) % 2
ax[0].imshow(img, cmap="Greys", alpha=0.25)
for r, c in board:
    ax[0].text(c, r, "♛", ha="center", va="center", fontsize=26, color="C3")
ax[0].set(title="8-Queens solved as a SAT problem", xticks=[], yticks=[])
ax[0].grid(False)
ax[1].bar([str(n) for n in range(4, 9)], calls, color="C0")
ax[1].set(title="DPLL recursive calls", xlabel="board size N", ylabel="calls")
plt.show()
