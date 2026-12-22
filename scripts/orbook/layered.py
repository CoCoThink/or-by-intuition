"""分层图搜索：不备候选路，直接在当前占用下找光路。

一层对应一个波长；状态 = (节点, 波长)；标签 = (代价, 本段长度, 走过的节点)；
每个状态保留一组互不支配的标签；搜索时直接读取当前占用，不预先算候选路。
对一条业务、在当前占用下，结果是精确的；对全部业务不是。
"""
from __future__ import annotations
from heapq import heappush, heappop
from itertools import count
from math import inf
from .disjoint import suurballe
from .graph import edge, edges_of
from .shortest import dijkstra


# [layeredroute]
def layered_route(adj, free, W, s, t, reach=inf, regen=(), price=1, must=(), stats=None):
    """返回 (代价, [(节点, 波长), ...])；代价 = 长度 + price × 再生次数。"""
    bit = {v: 1 << i for i, v in enumerate(adj)}
    need = sum(bit[v] for v in must)
    critical, made, rounds = bit[s], 0, 0         # 要紧的城市：不许重复经过
    while True:
        cost, path, n = layer_search(adj, free, W, s, t, reach, regen, price,
                                     bit, need, critical)
        made, rounds = made + n, rounds + 1
        cities = physical(path) if path else ()
        twice = sum(bit[v] for v in set(cities) if cities.count(v) > 1)
        if not twice:                             # 松弛解没有走回头路，它就是最优解
            if stats is not None:
                stats.update(made=made, rounds=rounds)
            return cost, path
        critical |= twice                         # 只收紧出问题的城市，再搜一遍
# [/layeredroute]


# [layersearch]
def layer_search(adj, free, W, s, t, reach, regen, price, bit, need, critical):
    h = dijkstra(adj, t)[0]                       # 到终点的长度下界，供 A* 使用
    kept, tick, made = {}, count(), W

    def beaten(q, c, g, seen):                    # 有没有一张处处不差的旧标签
        return any(a <= c and b <= g
                   and not z & ~seen & critical   # 要紧的城市，它没有多走
                   and not seen & ~z & need       # 必经的城市，它没有少走
                   for a, b, z in kept.get(q, ()))

    heap = [(h[s], next(tick), 0, 0, bit[s], ((s, w),)) for w in range(W) if s in h]
    while heap:
        _, _, c, g, seen, path = heappop(heap)
        v, w = path[-1]
        if v == t and not need & ~seen:
            return c, path, made
        if v == t or beaten((v, w), c, g, seen):
            continue
        kept.setdefault((v, w), []).append((c, g, seen))
        moves = [(c + l, g + l, seen | bit[u], (u, w))      # 层内：走一条光纤
                 for u, l in adj[v].items() if free[edge(v, u)] >> w & 1
                 and g + l <= reach and not seen & bit[u] & critical]
        if v in regen and v != s and path[-2][0] != v:      # 层间：再生并可换波长
            moves += [(c + price, 0, seen, (v, x)) for x in range(W)]
        for c2, g2, z2, q in moves:
            if not beaten(q, c2, g2, z2):
                heappush(heap, (c2 + h[q[0]], next(tick), c2, g2, z2, path + (q,)))
                made += 1
    return inf, None, made
# [/layersearch]


# [components]
def components(adj, free, W, regen=()):
    """并查集：把每层空闲光纤的两端、再生城市的各层并到一起。返回查询函数。"""
    root = {(v, w): (v, w) for v in adj for w in range(W)}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]               # 顺手把路径减半
            x = root[x]
        return x

    for (u, v), mask in free.items():
        for w in range(W):
            if mask >> w & 1:
                root[find((u, w))] = find((v, w))
    for v in regen:
        for w in range(1, W):
            root[find((v, w))] = find((v, 0))
    groups = lambda v: {find((v, w)) for w in range(W)}
    return lambda s, t: bool(groups(s) & groups(t))
# [/components]


# [layeredpair]
def by_length(adj, s, t):
    """按长度从短到长，逐条给出简单路；用多少取多少。"""
    h = dijkstra(adj, t)[0]
    heap = [(h[s], 0, (s,))] if s in h else []
    while heap:
        _, d, p = heappop(heap)
        if p[-1] == t:
            yield d, p
            continue
        for u, l in adj[p[-1]].items():
            if u not in p:
                heappush(heap, (d + l + h[u], d + l, p + (u,)))


def layered_pair(adj, free, W, s, t, **rule):
    """边分离的主备两条光路，总代价最小。返回 (总代价, 主路, 备路)。"""
    usable = {u: {v: l for v, l in n.items() if free[edge(u, v)]} for u, n in adj.items()}
    bound = suurballe(usable, s, t)[0] if t in dijkstra(usable, s)[0] else inf
    best = (inf, None, None)
    for d, p in by_length(usable, s, t):
        if best[0] <= bound or 2 * d >= best[0] or bound == inf:
            break                                 # 碰到下界，或较短的一条已超过一半
        mine = set(edges_of(p))
        only = {e: m if e in mine else 0 for e, m in free.items()}
        rest = {e: 0 if e in mine else m for e, m in free.items()}
        a, first = layered_route(adj, only, W, s, t, **rule)
        b, second = layered_route(adj, rest, W, s, t, **rule) if first else (inf, None)
        best = min(best, (a + b, first, second), key=lambda x: x[0])
    return best
# [/layeredpair]


def occupy_layers(free, path):
    """按标签路径占用波长；返回经过的 (边, 波长) 列表。"""
    used = []
    for (u, w), (v, _) in zip(path, path[1:]):
        if u != v:
            free[edge(u, v)] &= ~(1 << w)
            used.append((edge(u, v), w))
    return used


def layered_online(adj, demands, W, order, reach=inf, regen=(), price=1):
    """逐条到达，逐条搜索。返回 (计划, 占用表, 累计标签数)。"""
    from .rwa import free_table
    free, plan, labels = free_table(adj, W), {}, 0
    for d in order:
        info = {}
        cost, path = layered_route(adj, free, W, *demands[d], reach, regen, price, stats=info)
        labels += info['made']
        if path:
            occupy_layers(free, path)
            plan[d] = (cost, path)
    return plan, free, labels


def physical(path):
    """去掉换层步，只留节点序列。"""
    out = [path[0][0]]
    for v, _ in path[1:]:
        if v != out[-1]:
            out.append(v)
    return tuple(out)
