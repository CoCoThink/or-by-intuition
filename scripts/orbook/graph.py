"""图的公共约定：adj[u][v] = 权重；无向边存成两条方向相反的弧。"""
from __future__ import annotations


def undirected(edges):
    """edges: {(u, v): w} -> 邻接字典。"""
    adj = {}
    for (u, v), w in edges.items():
        adj.setdefault(u, {})[v] = w
        adj.setdefault(v, {})[u] = w
    return {u: dict(sorted(nbrs.items())) for u, nbrs in sorted(adj.items())}


def arcs(path):
    return list(zip(path, path[1:]))


def edge(u, v):
    """无向边的标准写法：端点按字典序排列。"""
    return (u, v) if u <= v else (v, u)


def edges_of(path):
    return [edge(u, v) for u, v in arcs(path)]


def length(adj, path):
    return sum(adj[u][v] for u, v in arcs(path))


def simple_paths(adj, s, t, prefix=None):
    """按字典序枚举全部简单路；只用于小图的穷举核对。"""
    prefix = prefix or [s]
    if s == t:
        yield tuple(prefix)
        return
    for v in adj[s]:
        if v not in prefix:
            yield from simple_paths(adj, v, t, prefix + [v])
