"""最小生成树：Kruskal 与并查集、Prim，以及沿树绕行得到的近似巡回。"""
from __future__ import annotations
from heapq import heappush, heappop
from .graph import edge


# [kruskal]
def kruskal(nodes, edges):
    """edges: {(u, v): 长度}。从短到长逐条看，两端不在同一组就选。返回 (总长, 逐条记录)。"""
    root = {v: v for v in nodes}

    def find(v):                             # 沿着“上级”找到组长
        while root[v] != v:
            root[v] = root[root[v]]          # 顺手把路径减半
            v = root[v]
        return v

    total, rows = 0, []
    for (u, v), w in sorted(edges.items(), key=lambda x: (x[1], x[0])):
        a, b = find(u), find(v)
        if a != b:                           # 选中，两组并成一组
            root[b] = a
            total += w
        rows.append(((u, v), w, a != b))
    return total, rows
# [/kruskal]


# [prim]
def prim(adj, s):
    """从 s 长出一棵树，每次接上离树最近的点。与 Dijkstra 只差压进堆的键。"""
    done, tree = set(), []
    heap = [(0, s, None)]
    while heap:
        w, v, u = heappop(heap)
        if v in done:
            continue
        done.add(v)
        if u is not None:
            tree.append((u, v))
        for x, l in adj[v].items():
            if x not in done:
                heappush(heap, (l, x, v))    # Dijkstra 在这里压的是 w + l
    return sum(adj[u][v] for u, v in tree), tree
# [/prim]


def tree_edges(nodes, edges):
    return [e for e, _, ok in kruskal(nodes, edges)[1] if ok]


# [treetour]
def tree_tour(D, s):
    """沿最小生成树先深后广走一遍，去过的城市直接跳过。距离须满足三角不等式。"""
    pairs = {edge(u, v): D[u][v] for u in D for v in D if u < v}
    total, rows = kruskal(D, pairs)
    near = {v: [] for v in D}
    for (u, v), _, ok in rows:
        if ok:
            near[u].append(v)
            near[v].append(u)
    tour, stack = [], [s]
    while stack:
        v = stack.pop()
        if v not in tour:
            tour.append(v)
            stack += sorted(near[v], key=lambda x: (-D[v][x], x))      # 近的后压，先走
    return total, tuple(tour)
# [/treetour]
