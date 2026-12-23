"""0-1 建模：集合覆盖与贪心、选址的两种写法。需要 scipy（HiGHS）。"""
from __future__ import annotations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


# [greedycover]
def greedy_cover(reach, fee):
    """reach[u]：在 u 设站能管到的城市。每次选平均最便宜的。返回 (总费用, 依次选的站)。"""
    left, chosen = set().union(*reach.values()), []
    while left:
        useful = [u for u in reach if reach[u] & left]
        u = min(useful, key=lambda u: fee[u] / len(reach[u] & left))
        chosen.append(u)
        left -= reach[u]
    return sum(fee[u] for u in chosen), chosen
# [/greedycover]


def cover(reach, fee, relax=False):
    """集合覆盖的整数规划或线性松弛。返回 (最优值, 各站取值)。"""
    U = list(reach)
    V = sorted(set().union(*reach.values()))
    A = np.array([[int(v in reach[u]) for u in U] for v in V])
    r = milp([fee[u] for u in U], constraints=LinearConstraint(A, 1, np.inf), bounds=Bounds(0, 1),
             integrality=np.full(len(U), 0 if relax else 1))
    return r.fun, dict(zip(U, r.x))


# [facility]
def facility(D, fee, tight=True, relax=False):
    """开哪几座站，每座城市归谁管。tight 选择分写还是合写。返回 (总费用, 各站开关)。"""
    V, n = list(D), len(D)
    cost = [fee] * n + [D[i][j] for i in V for j in V]     # n 个开关，再加 n×n 个归属
    use = lambda i, j: n + i * n + j         # “城市 j 归站 i 管”是第几个变量
    A, low, high = [], [], []

    def rule(pairs, lo, hi):                 # 添一条约束：lo <= Σ 系数 × 变量 <= hi
        A.append(np.zeros(len(cost)))
        for k, v in pairs:
            A[-1][k] = v
        low.append(lo)
        high.append(hi)

    for j in range(n):                       # 每座城市恰好归一座站
        rule([(use(i, j), 1) for i in range(n)], 1, 1)
    for i in range(n):
        if tight:                            # 分写：每个归属 <= 开关
            for j in range(n):
                rule([(use(i, j), 1), (i, -1)], -np.inf, 0)
        else:                                # 合写：归属之和 <= n × 开关
            rule([(use(i, j), 1) for j in range(n)] + [(i, -n)], -np.inf, 0)
    rules = LinearConstraint(np.array(A), low, high)
    whole = [0 if relax else 1] * n + [0] * (n * n)        # 开关定了，归属自然是 0 或 1
    r = milp(cost, constraints=rules, bounds=Bounds(0, 1), integrality=whole)
    return r.fun, dict(zip(V, r.x[:n]))
# [/facility]
