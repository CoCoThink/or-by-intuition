"""博弈：矩阵博弈的线性规划与轮流应对，以及各走各的时的平衡。"""
from __future__ import annotations
from itertools import permutations
import numpy as np
from scipy.optimize import linprog


# [matrixgame]
def matrix_game(loss):
    """loss[i][j]：我选 i、对手选 j 时我的损失。返回 (博弈值, 我的比例, 对手的比例)。"""
    A = np.array(loss, float)
    m, n = A.shape                           # 变量：m 个比例，再加一个压住所有列的 v
    r = linprog([0] * m + [1], A_ub=np.c_[A.T, -np.ones(n)], b_ub=np.zeros(n),
                A_eq=[[1] * m + [0]], b_eq=[1], bounds=[(0, None)] * m + [(None, None)])
    return r.fun, r.x[:m], -r.ineqlin.marginals              # 对手的比例就是影子价格
# [/matrixgame]


# [fictitious]
def fictitious_play(loss, rounds):
    """双方轮流针对对方以往的平均做法选最好的应对。返回每轮的 (下界, 上界) 与两边的次数。"""
    m, n = len(loss), len(loss[0])
    mine, yours = [0] * m, [0] * n
    row, col = [0] * m, [0] * n              # 累计损失：我每一行的，对手每一列的
    rows, low, high = [], -float('inf'), float('inf')
    i = 0
    for k in range(1, rounds + 1):
        mine[i] += 1
        col = [c + loss[i][j] for j, c in enumerate(col)]
        j = max(range(n), key=col.__getitem__)
        high = min(high, col[j] / k)         # 按我的比例，对手最多能让我损失这么多
        yours[j] += 1
        row = [r + loss[x][j] for x, r in enumerate(row)]
        i = min(range(m), key=row.__getitem__)
        low = max(low, row[i] / k)           # 按对手的比例，我至少要损失这么多
        rows.append((low, high))
    return rows, mine, yours
# [/fictitious]


# [equilibrium]
def equilibrium(routes, delay, users):
    """每人轮流换到对自己最快的路，直到没人想换。delay[e](x)：路段 e 上有 x 人时的用时。"""
    choice, moved = [0] * users, True
    while moved:
        moved = False
        for k in range(users):
            others = [routes[c] for i, c in enumerate(choice) if i != k]
            load = lambda e: 1 + sum(e in q for q in others)           # 我也走 e 时的人数
            time = lambda r: sum(delay[e](load(e)) for e in routes[r])
            best = min(range(len(routes)), key=time)
            if time(best) < time(choice[k]) - 1e-12:
                choice[k], moved = best, True
    total = {e: sum(e in routes[c] for c in choice) for e in delay}
    return choice, [sum(delay[e](total[e]) for e in routes[c]) for c in choice]
# [/equilibrium]


# [shapley]
def shapley(players, cost):
    """按“先来后到”的全部次序取平均：每人分摊自己到来时新增的费用。"""
    share, orders = {p: 0 for p in players}, list(permutations(players))
    for order in orders:
        for i, p in enumerate(order):
            share[p] += cost(frozenset(order[:i + 1])) - cost(frozenset(order[:i]))
    return {p: v / len(orders) for p, v in share.items()}
# [/shapley]
