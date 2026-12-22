"""Bellman-Held-Karp：必经点次序的子集动态规划。"""
from __future__ import annotations
from heapq import heappush, heappop
from itertools import combinations, permutations
from math import inf
from .shortest import dijkstra, path_to


def closure(adj, points=None):
    """度量闭包：任意两点间的最短距离与对应路径。"""
    points = list(points or adj)
    dist, route = {}, {}
    for u in points:
        d, prev, _ = dijkstra(adj, u)
        dist[u] = {v: d[v] for v in points}
        route[u] = {v: path_to(prev, u, v) for v in points}
    return dist, route


# [bhk]
def bhk(dist, s, t, must):
    """从 s 出发，经过 must 中每个点，到 t 结束。返回 (长度, 次序, 表)。"""
    table = {(frozenset([v]), v): (dist[s][v], s) for v in must}
    for size in range(2, len(must) + 1):
        for group in combinations(must, size):
            S = frozenset(group)
            for v in group:                  # v 是最后访问的必经点
                table[S, v] = min((table[S - {v}, u][0] + dist[u][v], u)
                                  for u in group if u != v)
    S = frozenset(must)
    total, v = min((table[S, v][0] + dist[v][t], v) for v in must)
    order = [t]
    while v != s:                            # 沿“上一个点”倒着走回去
        order.append(v)
        S, v = S - {v}, table[S, v][1]
    return total, tuple([s] + order[::-1]), table
# [/bhk]


def brute(dist, s, t, must):
    return min((sum(dist[a][b] for a, b in zip((s, *p, t), (*p, t))), (s, *p, t))
               for p in permutations(must))


def nearest_neighbor(dist, s, t, must):
    order, left = [s], set(must)
    while left:
        v = min(left, key=lambda x: (dist[order[-1]][x], x))
        order.append(v)
        left.remove(v)
    order.append(t)
    return sum(dist[a][b] for a, b in zip(order, order[1:])), tuple(order)


def expand(route, order):
    """把必经点次序展开成原图上的节点序列。"""
    full = [order[0]]
    for a, b in zip(order, order[1:]):
        full += route[a][b][1:]
    return tuple(full)


# [masksearch]
def mask_dijkstra(adj, s, t, must):
    """直接在 (节点, 已访问必经点) 状态图上跑 Dijkstra，不用先算两两最短路。"""
    bit = {v: 1 << i for i, v in enumerate(must)}
    full = (1 << len(must)) - 1
    start = (s, bit.get(s, 0))
    dist, prev, heap, pops = {start: 0}, {}, [(0, start)], 0
    while heap:
        d, state = heappop(heap)
        if d > dist[state]:
            continue
        pops += 1
        u, mask = state
        if u == t and mask == full:
            path = [state]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return d, tuple(v for v, _ in reversed(path)), pops
        for v, w in adj[u].items():
            nxt = (v, mask | bit.get(v, 0))
            if d + w < dist.get(nxt, inf):
                dist[nxt], prev[nxt] = d + w, state
                heappush(heap, (d + w, nxt))
    return inf, None, pops
# [/masksearch]


def bhk_tour(dist, start=None):
    """闭合巡回的最优值：起点固定，其余点都是必经点。用整数位集，适合 14 点左右。"""
    nodes = list(dist)
    s = start or nodes[0]
    rest = [v for v in nodes if v != s]
    n = len(rest)
    D = [[dist[a][b] for b in rest] for a in rest]
    best = [[inf] * n for _ in range(1 << n)]
    for i, v in enumerate(rest):
        best[1 << i][i] = dist[s][v]
    for S in range(1, 1 << n):
        row = best[S]
        for i in range(n):
            if row[i] == inf:
                continue
            base, di = row[i], D[i]
            for j in range(n):
                if not S >> j & 1 and base + di[j] < best[S | 1 << j][j]:
                    best[S | 1 << j][j] = base + di[j]
    S = (1 << n) - 1
    i = min(range(n), key=lambda i: best[S][i] + dist[rest[i]][s])
    total, tour = best[S][i] + dist[rest[i]][s], [i]
    while S != 1 << i:
        T = S ^ 1 << i
        i = next(j for j in range(n) if T >> j & 1 and best[T][j] + D[j][i] == best[S][i])
        S = T
        tour.append(i)
    return total, (s, *[rest[i] for i in reversed(tour)])
