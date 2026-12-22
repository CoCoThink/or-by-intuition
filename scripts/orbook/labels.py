"""多标签算法：资源约束最短路与双目标最短路。标签 = (费用, 长度, 路径)。"""
from __future__ import annotations
from heapq import heappush, heappop
from math import inf


def dominates(a, b):
    """a 每项都不比 b 差。调用前已排除同一标签。"""
    return all(x <= y for x, y in zip(a, b))


# [rcsp]
def pareto_labels(cost, leng, s, t, limit=inf, bound=None):
    """返回 t 处的全部非支配 (费用, 长度, 路径)，以及 (生成, 保留) 标签数。"""
    bound = bound or {}                      # bound[v]：v 到 t 的最短长度下界
    kept = {v: [] for v in cost}
    heap, made = [(0, 0, (s,))], 1
    while heap:
        c, l, path = heappop(heap)
        v = path[-1]
        if any(dominates(old[:2], (c, l)) for old in kept[v]):
            continue
        kept[v].append((c, l, path))
        if v == t:
            continue
        for w in cost[v]:
            c2, l2 = c + cost[v][w], l + leng[v][w]
            if w in path or l2 + bound.get(w, 0) > limit:
                continue                     # 超长，或肯定会超长
            if not any(dominates(old[:2], (c2, l2)) for old in kept[w]):
                heappush(heap, (c2, l2, path + (w,)))
                made += 1
    return kept[t], (made, sum(map(len, kept.values())))
# [/rcsp]


def rcsp(cost, leng, s, t, limit, bound=None):
    """最小费用且长度不超过 limit 的路。费用最小的标签最先出堆。"""
    labels, stats = pareto_labels(cost, leng, s, t, limit, bound)
    return (labels[0] if labels else (inf, inf, None)), stats
