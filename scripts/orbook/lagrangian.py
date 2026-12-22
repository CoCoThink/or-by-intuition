"""拉格朗日松弛：单约束的割线法、多约束的投影次梯度，以及巡回的 1-树界。"""
from __future__ import annotations
from math import inf
from .graph import edge, edges_of, length
from .shortest import shortest


def priced(cost, leng, lam):
    """每条边的综合价：费用 + λ × 长度。"""
    return {u: {v: cost[u][v] + lam * leng[u][v] for v in cost[u]} for u in cost}


# [larac]
def larac(cost, leng, s, t, limit):
    """割线法求 max_λ L(λ)。返回 (界, λ, 可行路, 每轮记录)。"""
    cheap = shortest(cost, s, t)[1]          # λ=0：只看费用
    short = shortest(leng, s, t)[1]          # λ→∞：只看长度
    if length(leng, cheap) <= limit:
        return length(cost, cheap), 0, cheap, []
    rows = []
    while True:
        lam = ((length(cost, short) - length(cost, cheap))
               / (length(leng, cheap) - length(leng, short)))
        value, path = shortest(priced(cost, leng, lam), s, t)
        rows.append((lam, cheap, short, path, value - lam * limit))
        if abs(value - length(priced(cost, leng, lam), cheap)) < 1e-9:
            return value - lam * limit, lam, short, rows   # 没有更低的线，到顶
        if length(leng, path) <= limit:
            short = path
        else:
            cheap = path
# [/larac]


# [projected]
def capacity_dual(adj, demands, W, step, rounds):
    """松弛每条边的容量 W。各业务独立走“长度 + 价格”最短路。"""
    lam = {edge(u, v): 0.0 for u in adj for v in adj[u]}
    best, rows = -inf, []
    for k in range(1, rounds + 1):
        g = {u: {v: adj[u][v] + lam[edge(u, v)] for v in adj[u]} for u in adj}
        paths = {d: shortest(g, s, t) for d, (s, t) in demands.items()}
        value = sum(p[0] for p in paths.values()) - W * sum(lam.values())
        best = max(best, value)
        load = {e: 0 for e in lam}
        for _, p in paths.values():
            for e in edges_of(p):
                load[e] += 1
        routes = {d: p for d, (_, p) in paths.items()}
        rows.append((k, value, best, dict(lam), load, routes))
        a = step(k)
        for e in lam:                        # 超载涨价，空闲降价，不低于 0
            lam[e] = max(0.0, lam[e] + a * (load[e] - W))
    return best, rows
# [/projected]


# [onetree]
def one_tree_bound(D, upper, rounds=400, theta=2.0):
    """Held-Karp 1-树界：松弛“每点度数为 2”，λ 无符号限制。"""
    n = len(D)
    pi, best, best_at = [0.0] * n, -inf, 0
    for k in range(rounds):
        cost = lambda i, j: D[i][j] + pi[i] + pi[j]
        deg, total = [0] * n, 0.0
        near = {j: (cost(1, j), 1) for j in range(2, n)}     # Prim，不含点 0
        while near:
            j = min(near, key=lambda x: near[x][0])
            w, i = near.pop(j)
            total += w
            deg[i] += 1
            deg[j] += 1
            for x in near:
                if cost(j, x) < near[x][0]:
                    near[x] = (cost(j, x), j)
        for j in sorted(range(1, n), key=lambda x: cost(0, x))[:2]:
            total += cost(0, j)
            deg[0] += 1
            deg[j] += 1
        value = total - 2 * sum(pi)
        if value > best + 1e-9:
            best, best_at = value, k
        elif k - best_at >= 20:              # 久未改进，步长减半
            theta, best_at = theta / 2, k
        norm = sum((d - 2) ** 2 for d in deg)
        if norm == 0:
            break
        a = theta * (upper - value) / norm
        pi = [p + a * (d - 2) for p, d in zip(pi, deg)]
    return best
# [/onetree]
