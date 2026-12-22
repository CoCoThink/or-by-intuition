"""再生器共用：主备分离的业务，备路上的再生器只在故障时启用，因此可以共用。"""
from __future__ import annotations
from collections import Counter
from itertools import combinations
from math import inf
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from .graph import edges_of, length
from .layered import by_length


# [stops]
def stops(adj, path, reach):
    """再生次数最少的全部停靠方案；每段长度不超过 reach。无解时返回空表。"""
    for k in range(len(path) - 1):
        good = []
        for cut in combinations(range(1, len(path) - 1), k):
            ends = (0, *cut, len(path) - 1)
            if all(length(adj, path[i:j + 1]) <= reach for i, j in zip(ends, ends[1:])):
                good.append(tuple(path[i] for i in cut))
        if good:
            return good
    return []
# [/stops]


def options(adj, s, t, reach, limit=inf, pool=inf):
    """主备方案 (主路, 备路, 主路再生城市, 备路再生城市)，按总长从小到大。

    pool 限制参与配对的路数，limit 限制配出的对数；不限时枚举全部。
    """
    routes, pairs = [], []
    for d, p in by_length(adj, s, t):
        if stops(adj, p, reach):
            routes.append((d, p))
        if len(routes) >= pool:
            break
    for (a, p), (b, q) in combinations(routes, 2):
        if not set(edges_of(p)) & set(edges_of(q)):
            pairs += [(a + b, p, q), (a + b, q, p)]
    pairs.sort(key=lambda x: (x[0], length(adj, x[1]), x[1]))
    return [(p, q, a, b) for _, p, q in pairs[:limit if limit < inf else None]
            for a in stops(adj, p, reach) for b in stops(adj, q, reach)]


# [regencount]
def regen_count(plan, share=True):
    """每座城市要装几台：主路的专用，备路的在各种单根光纤故障下取最大值。"""
    fixed = Counter(v for _, _, a, _ in plan for v in a)
    if not share:
        return fixed + Counter(v for *_, b in plan for v in b)
    spare = Counter()
    for f in {e for p, *_ in plan for e in edges_of(p)}:       # 假设光纤 f 断了
        hit = Counter(v for p, _, _, b in plan if f in edges_of(p) for v in b)
        spare |= hit                                           # 逐城取较大者
    return fixed + spare
# [/regencount]


# [regenilp]
def share_ilp(adj, choices, M=100, relax=False):
    """每条业务选一个主备方案，最小化 M × 再生器台数 + 总长。返回 (目标值, 所选方案)。"""
    cols = [(d, o) for d, os in enumerate(choices) for o in os]
    cities, fibers = list(adj), sorted({e for _, o in cols for e in edges_of(o[0])})
    n = len(cols)
    cost = [length(adj, o[0]) + length(adj, o[1]) for _, o in cols] + [M] * len(cities)
    pick = lil_matrix((len(choices), n + len(cities)))         # 每条业务恰选一个
    room = lil_matrix((len(cities) * len(fibers), n + len(cities)))
    for j, (d, (p, q, a, b)) in enumerate(cols):
        pick[d, j] = 1
        for i, v in enumerate(cities):
            for k, f in enumerate(fibers):                     # 城市 v 在故障 f 下的用量
                room[i * len(fibers) + k, j] = (v in a) + (v in b and f in edges_of(p))
    for i in range(len(cities)):
        room[i * len(fibers):(i + 1) * len(fibers), n + i] = -1       # 不超过安装台数
    r = milp(cost, integrality=np.full(n + len(cities), 0 if relax else 1),
             bounds=Bounds(0, [1] * n + [inf] * len(cities)),
             constraints=[LinearConstraint(pick.tocsr(), 1, 1),
                          LinearConstraint(room.tocsr(), -inf, 0)])
    return r.fun, [cols[j][1] for j in range(n) if r.x[j] > .5]
# [/regenilp]
