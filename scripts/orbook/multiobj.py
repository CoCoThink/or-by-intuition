"""多目标：加权和、ε-约束、非支配排序与拥挤距离。"""
from __future__ import annotations
from math import inf
from .graph import length
from .labels import dominates, rcsp
from .lagrangian import priced
from .shortest import shortest


# [front]
def pareto(points):
    """两目标都越小越好。先按第一目标排序，再看第二目标是否刷新最小值。"""
    front, best = [], inf
    for p in sorted(points):
        if p[1] < best:
            front.append(p)
            best = p[1]
    return front
# [/front]


def weighted_points(cost, leng, s, t, weights):
    out = []
    for lam in weights:
        _, p = shortest(priced(cost, leng, lam), s, t)
        out.append((lam, length(cost, p), length(leng, p), p))
    return out


# [epsilon]
def epsilon_front(cost, leng, s, t):
    """反复收紧长度上限，逐个取出全部非支配点。长度为整数，每次减 1 即可。"""
    front, limit = [], inf
    while True:
        (c, l, path), _ = rcsp(cost, leng, s, t, limit)
        if path is None:
            return front
        front.append((c, l, path))
        limit = l - 1
# [/epsilon]


# [nds]
def fronts(points):
    """非支配排序：剥洋葱式地一层层取出前沿。"""
    left, layers = list(points), []
    while left:
        layer = [p for p in left if not any(q != p and dominates(q, p) for q in left)]
        layers.append(sorted(layer))
        left = [p for p in left if p not in layer]
    return layers


def crowding(layer):
    """拥挤距离：左右邻居张成的归一化跨度之和；两端记为无穷。"""
    dist = {p: 0.0 for p in layer}
    for k in (0, 1):
        s = sorted(layer, key=lambda p: p[k])
        span = s[-1][k] - s[0][k] or 1
        dist[s[0]] = dist[s[-1]] = inf
        for a, b, c in zip(s, s[1:], s[2:]):
            dist[b] += (c[k] - a[k]) / span
    return dist
# [/nds]
