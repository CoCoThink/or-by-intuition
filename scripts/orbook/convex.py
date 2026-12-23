"""非线性优化：梯度下降、障碍法（内点法）和 Frank–Wolfe。"""
from __future__ import annotations
import numpy as np
from .graph import arcs, edge
from .shortest import shortest


# [descend]
def descend(slope, x, step, rounds):
    """沿斜率的反方向走，步子等于 step × 斜率。"""
    path = [x]
    for _ in range(rounds):
        x -= step * slope(x)
        path.append(x)
    return path
# [/descend]


# [barrier]
def barrier(c, A, b, x, mu, rounds=50):
    """最大化 c·x + mu × (各项剩余与各变量的对数之和)。x 须严格在内部。返回 (解, 价格)。"""
    c, A, b, x = (np.asarray(v, float) for v in (c, A, b, x))
    for _ in range(rounds):
        s = b - A @ x                                          # 剩余，始终大于 0
        g = c - A.T @ (mu / s) + mu / x                        # 梯度
        H = A.T @ np.diag(mu / s ** 2) @ A + np.diag(mu / x ** 2)      # 弯曲程度（取负号）
        d = np.linalg.solve(H, g)                              # 牛顿方向
        t = 1.0
        while min(b - A @ (x + t * d)) <= 0 or min(x + t * d) <= 0:
            t /= 2                                             # 不许碰到边界
        x = x + t * d
        if np.abs(d).max() < 1e-12:
            break
    return x, mu / (b - A @ x)
# [/barrier]


# [frankwolfe]
def frank_wolfe(adj, demands, total, slope, rounds):
    """total(e, x)、slope(e, x)：光纤 e 载 x 时的总代价与边际代价。返回 (流量, 记录)。"""
    def cheapest(x):                         # 以边际代价为边长，各业务走最短路
        g = {u: {v: slope(edge(u, v), x[edge(u, v)]) for v in adj[u]} for u in adj}
        y = {e: 0.0 for e in x}
        for s, t in demands.values():
            for u, v in arcs(shortest(g, s, t)[1]):
                y[edge(u, v)] += 1
        return y

    x = cheapest({edge(u, v): 0.0 for u in adj for v in adj[u]})
    rows, bound = [], -np.inf
    for _ in range(rounds):
        y = cheapest(x)
        value = sum(total(e, x[e]) for e in x)
        bound = max(bound, value + sum(slope(e, x[e]) * (y[e] - x[e]) for e in x))
        rows.append((value, bound))          # 凸函数在切线上方，切线的最小值就是下界
        lo, hi = 0.0, 1.0
        for _ in range(50):                  # 二分：在 x 与 y 的连线上找最低点
            t = (lo + hi) / 2
            up = sum(slope(e, x[e] + t * (y[e] - x[e])) * (y[e] - x[e]) for e in x) > 0
            lo, hi = (lo, t) if up else (t, hi)
        x = {e: x[e] + lo * (y[e] - x[e]) for e in x}
    return x, rows
# [/frankwolfe]
