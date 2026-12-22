"""分离路径对：贪心、Bhandari、Suurballe，以及节点分离与 SRLG 变体。"""
from __future__ import annotations
from math import inf
from .graph import arcs, edges_of, length
from .ksp import yen
from .shortest import bellman_ford, dijkstra, path_to, shortest


def without_edges(adj, banned):
    banned = set(banned)
    return {u: {v: w for v, w in n.items() if tuple(sorted((u, v))) not in banned}
            for u, n in adj.items()}


def greedy_pair(adj, s, t):
    d1, p1 = shortest(adj, s, t)
    d2, p2 = shortest(without_edges(adj, edges_of(p1)), s, t)
    return (d1 + d2, p1, p2)                 # p2 为 None 表示掉进陷阱


# [bhandari]
def bhandari(adj, s, t):
    _, p1 = shortest(adj, s, t)
    residual = {u: dict(nbrs) for u, nbrs in adj.items()}
    for u, v in arcs(p1):
        del residual[u][v]                   # 正向不能再走
        residual[v][u] = -adj[u][v]          # 反向走等于退掉这条边
    dist, prev = bellman_ford(residual, s)   # 有负边，Dijkstra 不适用
    if t not in dist:
        return inf, None, None
    p2 = path_to(prev, s, t)
    return (length(adj, p1) + dist[t], *decompose(cancel(p1, p2), s, t))


def cancel(p1, p2):
    """两条弧列合并，方向相反的成对抵消。"""
    pool = set(arcs(p1))
    for u, v in arcs(p2):
        if (v, u) in pool:
            pool.remove((v, u))
        else:
            pool.add((u, v))
    return pool


def decompose(pool, s, t):
    nxt = {}
    for u, v in sorted(pool):
        nxt.setdefault(u, []).append(v)
    paths = []
    for _ in range(2):
        path = [s]
        while path[-1] != t:
            path.append(nxt[path[-1]].pop(0))
        paths.append(tuple(path))
    return paths
# [/bhandari]


# [suurballe]
def suurballe(adj, s, t):
    dist, prev, _ = dijkstra(adj, s)         # 不提前停：要用全部势
    p1 = path_to(prev, s, t)
    reduced = {u: {v: w + dist[u] - dist[v] for v, w in nbrs.items()}
               for u, nbrs in adj.items() if u in dist}      # 处处非负，最短路树上为 0
    for u, v in arcs(p1):
        del reduced[u][v]
        reduced[v][u] = 0
    d2, p2 = shortest(reduced, s, t)         # 全非负，可以再用 Dijkstra
    if p2 is None:
        return inf, None, None
    return (2 * dist[t] + d2, *decompose(cancel(p1, p2), s, t))
# [/suurballe]


# [split]
def split_nodes(adj, s, t):
    """中间节点 v 拆成 (v,'in')->(v,'out')，零长度；起终点不拆。"""
    out = lambda v: v if v in (s, t) else (v, 'out')
    inn = lambda v: v if v in (s, t) else (v, 'in')
    new = {s: {}, t: {}}
    for v in adj:
        if v not in (s, t):
            new[(v, 'in')] = {(v, 'out'): 0}
            new[(v, 'out')] = {}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            new[out(u)][inn(v)] = w
    return new
# [/split]


def node_disjoint(adj, s, t):
    """拆点后有向弧成对出现，反向弧单独加入，再合并节点名。"""
    new = split_nodes(adj, s, t)
    # 节点名统一成字符串，避免 str 与 tuple 混排
    name = lambda v: v if isinstance(v, str) else f'{v[0]}.{v[1]}'
    g = {name(u): {name(v): w for v, w in n.items()} for u, n in new.items()}
    total, p, q = bhandari(g, s, t)
    if p is None:
        return total, None, None
    merge = lambda path: tuple(dict.fromkeys(v.split('.')[0] for v in path))
    return total, merge(p), merge(q)


# [srlg]
def srlg_pair(adj, s, t, group, K=50):
    """group[e] = 边 e 所属的风险组集合；按长度枚举第一条，第二条避开同组。"""
    best = (inf, None, None)
    for p in yen(adj, s, t, K):
        lp = length(adj, p)
        if 2 * lp >= best[0]:                # 不失一般性设 p 较短，可停
            break
        risky = set().union(*(group.get(e, {e}) for e in edges_of(p)))
        banned = {e for e in group if group[e] & risky} | set(edges_of(p))
        lq, q = shortest(without_edges(adj, banned), s, t)
        if lp + lq < best[0]:
            best = (lp + lq, p, q)
    return best
# [/srlg]
