"""列生成：路径变量的 LP 主问题 + 最短路定价，给出容量松弛下的界。"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from .graph import edge, edges_of, length
from .shortest import dijkstra, path_to


# [colgen]
def column_generation(adj, demands, W, penalty=100, tol=1e-7):
    """min 总长 + penalty × 拒绝量。返回 (界, 对偶价格, 列, 每轮记录)。"""
    links = sorted({edge(u, v) for u in adj for v in adj[u]})
    cols = []                                # 从“全部拒绝”起步，一条路也没有
    rows = []
    while True:
        value, x, pi, mu = solve_master(adj, demands, W, penalty, links, cols)
        g = {u: {v: adj[u][v] + mu[edge(u, v)] for v in adj[u]} for u in adj}
        fresh, trees = [], {}
        for d, (s, t) in demands.items():
            if s not in trees:               # 同一起点的业务共用一次 Dijkstra
                trees[s] = dijkstra(g, s)[:2]
            dist, prev = trees[s]
            if dist[t] < pi[d] - tol:        # 降低成本为负：这条路值得加入
                fresh.append((d, path_to(prev, s, t)))
        rows.append((len(cols), value, len(fresh)))
        if not fresh:
            return value, mu, dict(zip(cols, x)), rows
        cols += fresh
# [/colgen]


def solve_master(adj, demands, W, penalty, links, cols):
    names = list(demands)
    n, m = len(cols), len(names)
    cost = [length(adj, p) for _, p in cols] + [penalty] * m
    A_eq = lil_matrix((m, n + m))
    A_ub = lil_matrix((len(links), n + m))
    row_d = {d: i for i, d in enumerate(names)}
    row_e = {e: i for i, e in enumerate(links)}
    for i in range(m):
        A_eq[i, n + i] = 1                   # 拒绝变量
    for j, (d, p) in enumerate(cols):
        A_eq[row_d[d], j] = 1
        for e in edges_of(p):
            A_ub[row_e[e], j] = 1
    room = [W[e] if isinstance(W, dict) else W for e in links]    # 各光纤的波长数可以不同
    r = linprog(cost, A_ub=A_ub.tocsr(), b_ub=room, A_eq=A_eq.tocsr(),
                b_eq=np.ones(m), bounds=(0, None), method='highs')
    pi = dict(zip(names, r.eqlin.marginals))
    mu = {e: max(0.0, -v) for e, v in zip(links, r.ineqlin.marginals)}
    return r.fun, r.x[:n], pi, mu
