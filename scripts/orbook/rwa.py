"""RWA / RSA：位掩码占用表、首次命中、KSP 路线与次序上的搜索。"""
from __future__ import annotations
from collections import Counter
from itertools import combinations
from math import exp, inf
from .graph import edge, edges_of, length
from .ksp import yen


# [mask]
def free_table(adj, W):
    """每条边一个整数，第 i 位为 1 表示波长 i 空闲。"""
    return {edge(u, v): (1 << W) - 1 for u in adj for v in adj[u]}


def first_fit(free, path, width=1):
    """沿途按位与，得到处处空闲的波长；width>1 时要求连续 width 个槽。"""
    m = -1
    for e in edges_of(path):
        m &= free[e]
    for _ in range(width - 1):               # 连续性：与右移一位的自己再相与
        m &= m >> 1
    return (m & -m).bit_length() - 1 if m else None


def occupy(free, path, slot, width=1):
    for e in edges_of(path):
        free[e] &= ~(((1 << width) - 1) << slot)


def release(free, path, slot, width=1):
    for e in edges_of(path):
        free[e] |= ((1 << width) - 1) << slot
# [/mask]


def candidate_routes(adj, demands, K):
    cache, out = {}, {}
    for d, (s, t) in demands.items():
        if (s, t) not in cache:
            cache[s, t] = [(length(adj, p), p) for p in yen(adj, s, t, K)]
        out[d] = cache[s, t]
    return out


# [kspff]
def ksp_first_fit(adj, routes, W, order, width=None):
    """按 order 逐条处理；每条业务依次试候选路，首个能放下的就用。"""
    free, plan = free_table(adj, W), {}
    for d in order:
        n = width[d] if width else 1
        for _, path in routes[d]:
            slot = first_fit(free, path, n)
            if slot is not None:
                occupy(free, path, slot, n)
                plan[d] = (path, slot)
                break
    return plan, free
# [/kspff]


def summary(adj, demands, plan):
    """(被拒业务数, 总长)：先少拒绝，再省长度。"""
    return len(demands) - len(plan), sum(length(adj, p) for p, _ in plan.values())


def verify(adj, demands, plan, W, width=None):
    """独立核对：端点正确、同一光纤同一波长不重用。"""
    used = set()
    for d, (path, slot) in plan.items():
        assert {path[0], path[-1]} == set(demands[d]), d
        for e in edges_of(path):
            for w in range(slot, slot + (width[d] if width else 1)):
                assert 0 <= w < W and (e, w) not in used, (d, e, w)
                used.add((e, w))
    return True


# [ordersearch]
def order_search(adj, demands, routes, W, order, rounds, rng):
    """在“处理次序”上做邻域搜索：把一条业务提到前面，再整体重排一次。"""
    order = list(order)
    plan, _ = ksp_first_fit(adj, routes, W, order)
    now = summary(adj, demands, plan)
    for _ in range(rounds):
        blocked = [i for i, d in enumerate(order) if d not in plan]
        aim = blocked and rng.random() < 0.7  # 多数时候挑被拒的业务
        i = rng.choice(blocked) if aim else rng.randrange(len(order))
        j = rng.randrange(i + 1)
        trial = order[:i] + order[i + 1:]
        trial.insert(j, order[i])
        p2, _ = ksp_first_fit(adj, routes, W, trial)
        new = summary(adj, demands, p2)
        if new <= now:                       # 平移也接受，便于走出平台
            order, plan, now = trial, p2, new
    return now, plan, order
# [/ordersearch]


# [rwalns]
def rwa_alns(adj, demands, routes, W, plan, rounds, rng, q=(3, 10), T=(8.0, 0.1), M=100):
    """拆掉几条业务再重放。得分 = M × 被拒数 + 总长。"""
    free = free_table(adj, W)
    for p, s in plan.values():
        occupy(free, p, s)
    value = lambda pl: (M * (len(demands) - len(pl))
                        + sum(length(adj, p) for p, _ in pl.values()))
    plan, now = dict(plan), value(plan)
    best, keep = now, dict(plan)
    for k in range(rounds):
        old_plan, old_free = dict(plan), dict(free)
        waiting = [d for d in demands if d not in plan]
        if waiting and rng.random() < 0.8:   # 围着一条被拒业务的首选路拆
            hot = set(edges_of(rng.choice(routes[rng.choice(waiting)])[1]))
        else:
            hot = set(edges_of(rng.choice(list(plan.values()))[0]))
        near = [d for d, (p, _) in plan.items() if hot & set(edges_of(p))]
        for d in rng.sample(near, min(len(near), rng.randint(*q))):
            release(free, *plan.pop(d))
            waiting.append(d)
        rng.shuffle(waiting)
        for d in waiting:                    # 每条业务选“长度最省”的可放候选
            for _, path in routes[d]:
                slot = first_fit(free, path)
                if slot is not None:
                    occupy(free, path, slot)
                    plan[d] = (path, slot)
                    break
        new, temp = value(plan), T[0] * (T[1] / T[0]) ** (k / rounds)
        if new <= now or rng.random() < exp((now - new) / temp):
            now = new
            if now < best:
                best, keep = now, dict(plan)
        else:
            plan, free = old_plan, old_free
    return summary(adj, demands, keep), keep
# [/rwalns]


# [color]
def conflict_graph(paths):
    """两条路共用任何一条光纤就连一条边。paths: {业务: 路径}"""
    sets = {d: set(edges_of(p)) for d, p in paths.items()}
    return {a: {b for b in sets if b != a and sets[a] & sets[b]} for a in sets}


def greedy_color(graph, order=None):
    """按度数从大到小着色，每次用最小可用颜色。"""
    color = {}
    for v in order or sorted(graph, key=lambda v: (-len(graph[v]), v)):
        taken = {color[u] for u in graph[v] if u in color}
        color[v] = next(c for c in range(len(graph)) if c not in taken)
    return color
# [/color]


def loads(paths):
    return Counter(e for p in paths.values() for e in edges_of(p))


def light_cost(adj, free, p, reach, regen, price=1):
    """给定城市序列的最低代价：枚举在哪些城市再生，每段各自首次命中。不使用 layered.py 的任何代码。"""
    best, stops = inf, [i for i in range(1, len(p) - 1) if p[i] in regen]
    for k in range(len(stops) + 1):
        for cut in combinations(stops, k):
            ends = (0, *cut, len(p) - 1)
            parts = [p[i:j + 1] for i, j in zip(ends, ends[1:])]
            if all(length(adj, q) <= reach and first_fit(free, q) is not None for q in parts):
                best = min(best, length(adj, p) + price * k)
    return best
