"""马尔可夫链与马尔可夫决策：稳态分布、值迭代，以及它的线性规划写法。"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.optimize import linprog


# [stationary]
def stationary(P, rounds=10000):
    """P[i][j]：从状态 i 走到 j 的概率。反复往前推，直到各状态的比例不再变化。"""
    x = [1.0] + [0.0] * (len(P) - 1)
    for _ in range(rounds):
        new = [sum(x[i] * P[i][j] for i in range(len(P))) for j in range(len(P))]
        if max(abs(a - b) for a, b in zip(x, new)) < 1e-13:
            return new
        x = new
    return x
# [/stationary]


# [valueiteration]
def value_iteration(moves, discount, tol=1e-9):
    """moves[s][a] = [(概率, 收益, 下一状态)]。返回 (各状态的价值, 最优选择, 每轮记录)。"""
    V = {s: 0.0 for s in moves}
    rows = [dict(V)]
    while True:
        worth = lambda outs: sum(p * (r + discount * V[t]) for p, r, t in outs)
        look = {s: {a: worth(moves[s][a]) for a in moves[s]} for s in moves}
        new = {s: max(q.values()) for s, q in look.items()}
        gap = max(abs(new[s] - V[s]) for s in V)
        V = new
        rows.append(dict(V))
        if gap * discount / (1 - discount) < tol:            # 与真值的差不超过它
            return V, {s: max(q, key=q.get) for s, q in look.items()}, rows
# [/valueiteration]


def value_lp(moves, discount):
    """同一问题的线性规划：最小的一组 V，使每个选择都不能再占便宜。"""
    S = list(moves)
    A, b = [], []
    for s in S:
        for outs in moves[s].values():
            row = [0.0] * len(S)
            row[S.index(s)] -= 1
            for p, _, t in outs:
                row[S.index(t)] += discount * p
            A.append(row)
            b.append(-sum(p * r for p, r, _ in outs))
    r = linprog([1] * len(S), A_ub=A, b_ub=b, bounds=(None, None))
    return dict(zip(S, r.x))


# [admission]
def admission(W, calls, leave):
    """一根光纤 W 个波长，状态是占用数。calls: {类别: (到达概率, 收益)}。

    选择是“肯接哪几类”。每一步至多发生一件事：来一个请求，或以概率 leave 结束一条占用。
    """
    moves = {n: {} for n in range(W + 1)}
    for n in moves:
        for k in range(len(calls) + 1 if n < W else 1):      # 满了，谁也接不了
            for take in combinations(calls, k):
                outs = [(*calls[c], n + 1) for c in take]
                if n:
                    outs.append((n * leave, 0, n - 1))
                stay = 1 - sum(p for p, _, _ in outs)
                moves[n]['＋'.join(take) or '都不接'] = outs + [(stay, 0, n)]
    return moves
# [/admission]


def long_run(moves, policy):
    """固定选法之后，平均每步的收益。"""
    S = list(moves)
    P = [[sum(p for p, _, t in moves[s][policy[s]] if t == u) for u in S] for s in S]
    share = stationary(P)
    return sum(x * sum(p * r for p, r, _ in moves[s][policy[s]]) for x, s in zip(share, S)), share
