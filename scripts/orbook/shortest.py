"""最短路：Dijkstra、A*、Bellman-Ford。"""
from __future__ import annotations
from heapq import heappush, heappop
from math import inf


# [dijkstra]
def dijkstra(adj, s, t=None):
    dist, prev = {s: 0}, {}
    done, order = set(), []
    heap = [(0, s)]
    while heap:
        d, u = heappop(heap)
        if u in done:            # 旧记录：u 已用更小的距离出堆
            continue
        done.add(u)
        order.append(u)
        if u == t:
            break
        for v, w in adj[u].items():
            if v not in done and d + w < dist.get(v, inf):
                dist[v], prev[v] = d + w, u
                heappush(heap, (d + w, v))   # 不改旧记录，直接再压一条
    return dist, prev, order
# [/dijkstra]


def path_to(prev, s, t):
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return tuple(reversed(path))


def shortest(adj, s, t):
    """返回 (长度, 路径)；不可达时返回 (inf, None)。"""
    dist, prev, _ = dijkstra(adj, s, t)
    return (dist[t], path_to(prev, s, t)) if t in dist else (inf, None)


def dijkstra_trace(adj, s):
    """逐行记录：出堆节点与各节点的当前标签，用于印表。"""
    dist, prev, done, rows = {s: 0}, {}, [], []
    while len(done) < len(dist):
        u = min((v for v in dist if v not in done), key=lambda v: (dist[v], v))
        done.append(u)
        changed = []
        for v, w in adj[u].items():
            if v not in done and dist[u] + w < dist.get(v, inf):
                dist[v], prev[v] = dist[u] + w, u
                changed.append(v)
        rows.append((u, dist[u], dict(dist), dict(prev), changed))
    return rows


# [astar]
def astar(adj, s, t, h):
    dist, prev = {s: 0}, {}
    done, order = set(), []
    heap = [(h(s), s)]                       # 键：已走 + 预计还要走
    while heap:
        _, u = heappop(heap)
        if u in done:
            continue
        done.add(u)
        order.append(u)
        if u == t:
            break
        for v, w in adj[u].items():
            if v not in done and dist[u] + w < dist.get(v, inf):
                dist[v], prev[v] = dist[u] + w, u
                heappush(heap, (dist[v] + h(v), v))
    return dist, prev, order
# [/astar]


# [bellmanford]
def bellman_ford(adj, s):
    dist, prev = {s: 0}, {}
    for _ in range(len(adj)):
        changed = False
        for u in adj:
            for v, w in adj[u].items():
                if u in dist and dist[u] + w < dist.get(v, inf):
                    dist[v], prev[v] = dist[u] + w, u
                    changed = True
        if not changed:
            return dist, prev
    raise ValueError('图中有从起点可达的负环')
# [/bellmanford]
