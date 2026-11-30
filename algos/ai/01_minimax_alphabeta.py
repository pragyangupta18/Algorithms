# title: Game Search: Minimax & Alpha-Beta Pruning
# family: Adversarial search
# level: Intermediate
# summary: A perfect Tic-Tac-Toe player: look ahead through every future, and skip branches that cannot matter.
# idea: Minimax assumes both players play optimally: you pick the move that maximises your guaranteed score, the opponent picks the one that minimises it. The game tree grows exponentially, so alpha-beta pruning keeps the best score each side can already force (alpha, beta) and abandons a branch the moment it can no longer change the result. With good move ordering it searches about the square root of the nodes.
# pros: Optimal play in small games | Pruning gives the same answer with far fewer nodes
# cons: Exponential in depth | Needs an evaluation function for big games like chess
# complexity: Minimax O(b^d); alpha-beta O(b^(d/2)) best case
# tags: minimax, alpha-beta, game tree, tic-tac-toe, adversarial
import numpy as np
import matplotlib.pyplot as plt

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for i, j, k in LINES:
        if b[i] and b[i] == b[j] == b[k]:
            return b[i]
    return 0


nodes = 0


memo_ab = {}


def minimax(b, player, depth=0):  # +1 = X (max), -1 = O (min)
    global nodes
    nodes += 1
    w = winner(b)
    if w:
        return w
    if all(b) or depth >= 7:
        return 0
    vals = []
    for i in range(9):
        if not b[i]:
            b[i] = player
            vals.append(minimax(b, -player, depth + 1))
            b[i] = 0
    return max(vals) if player == 1 else min(vals)


def alphabeta(b, player, a=-2, be=2):
    global nodes
    nodes += 1
    w = winner(b)
    if w:
        return w
    if all(b):
        return 0
    best = -2 if player == 1 else 2
    for i in (4, 0, 2, 6, 8, 1, 3, 5, 7):  # centre and corners first = good ordering
        if not b[i]:
            b[i] = player
            v = alphabeta(b, -player, a, be)
            b[i] = 0
            if player == 1:
                best, a = max(best, v), max(a, v)
            else:
                best, be = min(best, v), min(be, v)
            if be <= a:
                break
    return best


def best_move(b, player):
    scores = {}
    for i in range(9):
        if not b[i]:
            b[i] = player
            scores[i] = alphabeta(b, -player)
            b[i] = 0
    pick = max(scores, key=lambda k: scores[k] * player)
    return pick, scores


nodes = 0
v1 = minimax([0] * 9, 1)
n_mm = nodes
nodes = 0
v2 = alphabeta([0] * 9, 1)
n_ab = nodes
print(f"value of empty board: minimax {v1}, alpha-beta {v2} (0 = draw with perfect play)")
print(f"nodes searched: minimax {n_mm:,} | alpha-beta {n_ab:,} | saved {100 * (1 - n_ab / n_mm):.1f}%")

# play 200 games: perfect player vs random player, and perfect vs perfect
rng = np.random.default_rng(0)


def play(px, po):
    b, turn = [0] * 9, 1
    while not winner(b) and not all(b):
        mv = (px if turn == 1 else po)(b, turn)
        b[mv] = turn
        turn = -turn
    return winner(b)


perfect = lambda b, p: best_move(b, p)[0]
rand = lambda b, p: int(rng.choice([i for i in range(9) if not b[i]]))
res_x = [play(perfect, rand) for _ in range(60)]
res_o = [play(rand, perfect) for _ in range(60)]
pp = [play(perfect, perfect) for _ in range(5)]
print(f"perfect as X vs random: {res_x.count(1)} wins, {res_x.count(0)} draws, {res_x.count(-1)} losses")
print(f"perfect as O vs random: {res_o.count(-1)} wins, {res_o.count(0)} draws, {res_o.count(1)} losses")
print("perfect vs perfect:", ["draw" if r == 0 else "win" for r in pp])

# show the move scores for a mid-game position
board = [1, 0, 0, 0, -1, 0, 0, 0, 1]
mv, sc = best_move(board[:], -1)
grid = np.full(9, np.nan)
for k, v in sc.items():
    grid[k] = v

fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
ax[0].bar(["Minimax", "Alpha-beta"], [n_mm, n_ab], color=["C3", "C2"])
ax[0].set(title="Nodes searched (full game tree)", ylabel="nodes")
for i, v in enumerate([n_mm, n_ab]):
    ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
ax[1].imshow(np.nan_to_num(grid.reshape(3, 3), nan=0), cmap="RdYlGn_r", vmin=-1, vmax=1)
for i in range(9):
    r, c = divmod(i, 3)
    sym = {1: "X", -1: "O", 0: ""}[board[i]]
    ax[1].text(c, r, sym or f"{sc[i]:+d}", ha="center", va="center", fontsize=22 if sym else 13)
ax[1].set(title=f"O to move: scores for each square (best = {mv})", xticks=[], yticks=[])
ax[1].grid(False)
ax[2].bar(["X wins", "draw", "O wins"], [res_x.count(1), res_x.count(0), res_x.count(-1)], color=["C2", "C7", "C3"])
ax[2].set_title("Perfect X vs random O (60 games)")
plt.show()
