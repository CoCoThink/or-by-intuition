"""端口优化：把小业务拼进大容量光路。每条光路两端各占一个端口，端口数 = 2 × 光路数。"""
from __future__ import annotations
from collections import Counter
from heapq import heappush, heappop
from itertools import combinations
from math import ceil, exp, inf
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from .graph import edge

# 业务 d = (起点, 终点, 流量)；光路 k 记在 ends[k] = (u, v)，余量记在 spare[k]；route[d] = 经过的光路编号。


# [insertflow]
def insert(D, C, ends, spare, route, d, flow, toll=1, new=100):
    """在“已有光路 + 可以新开的光路”上跑 Dijkstra，把业务 d 放进去。"""
    s, t, size = flow
    ride = 1 + toll * new * size / C               # 搭车费：占几成容量，分摊几成造价
    heap, done = [(0, 0, s, ())], set()
    links = {u: [] for u in D}
    for k, (u, v) in ends.items():
        if spare[k] >= size:                       # 装得下才能搭
            links[u].append((v, k))
            links[v].append((u, k))
    tick = 0
    while heap:
        cost, _, u, path = heappop(heap)
        if u == t:
            break
        if u in done:
            continue
        done.add(u)
        steps = [(v, ride, k) for v, k in links[u]]
        steps += [(v, new + D[u][v], None) for v in D if v != u]      # 新开一条
        for v, c, k in steps:
            if v not in done:
                tick += 1
                heappush(heap, (cost + c, tick, v, path + ((u, v, k),)))
    used = []
    for u, v, k in path:
        if k is None:
            k = max(ends, default=0) + 1
            ends[k], spare[k] = (u, v), C
        spare[k] -= size
        used.append(k)
    route[d] = tuple(used)
# [/insertflow]


def score(D, ends, new=100):
    return sum(new + D[u][v] for u, v in ends.values())


def greedy(D, C, flows, toll=1):
    """从大到小逐条放入。"""
    ends, spare, route = {}, {}, {}
    for d in sorted(flows, key=lambda d: -flows[d][2]):
        insert(D, C, ends, spare, route, d, flows[d], toll)
    return ends, spare, route


def direct(D, C, flows):
    """只合并端点相同的业务，不中转：首次适应装箱。"""
    ends, spare, route = {}, {}, {}
    for d in sorted(flows, key=lambda d: -flows[d][2]):
        s, t, size = flows[d]
        k = next((k for k in ends if set(ends[k]) == {s, t} and spare[k] >= size), None)
        if k is None:
            k = len(ends) + 1
            ends[k], spare[k] = (s, t), C
        spare[k] -= size
        route[d] = (k,)
    return ends, spare, route


# [groomdestroy]
def remove(state, flows, out):
    """拆下一批业务。空了的光路随之关闭，两个端口就省下来了。"""
    ends, spare, route = state
    for d in out:
        for k in route.pop(d):
            spare[k] += flows[d][2]
    busy = {k for ks in route.values() for k in ks}
    for k in set(ends) - busy:
        del ends[k], spare[k]


def scattered(state, q, rng):                      # 随便拆几条业务
    names = sorted(state[2])
    return rng.sample(names, min(len(names), rng.randint(*q)))


def emptiest(state, q, rng):                       # 拆掉装得较空的一条光路
    ends, spare, route = state
    k = max(rng.sample(sorted(ends), min(4, len(ends))), key=spare.get)
    return [d for d in route if k in route[d]]


def one_city(state, q, rng):                       # 拆掉同一座城市的两条光路
    ends, spare, route = state
    v = rng.choice(ends[rng.choice(sorted(ends))])
    near = [k for k in sorted(ends) if v in ends[k]]
    hit = set(rng.sample(near, min(2, len(near))))
    return [d for d in route if hit & set(route[d])]
# [/groomdestroy]


def groom_alns(D, C, flows, state, rounds, rng, q=(3, 10), T=(100.0, 3.0), toll=1):
    """框架与 tours.alns 相同：选算子、拆、装、按退火规则接受、更新权重。"""
    destroy, weight, tally = [scattered, emptiest, one_city], [1.0] * 3, Counter()
    now = best = score(D, state[0])
    keep = state
    for r in range(rounds):
        trial = tuple(dict(x) for x in state)
        i = rng.choices(range(3), weight)[0]
        out = destroy[i](trial, q, rng)
        remove(trial, flows, out)
        rng.shuffle(out)
        if rng.random() < .5:
            out.sort(key=lambda d: -flows[d][2])       # 一半时候先装大的
        for d in out:
            insert(D, C, *trial, d, flows[d], toll)
        value, temp = score(D, trial[0]), T[0] * (T[1] / T[0]) ** (r / rounds)
        gain = 9 if value < best else 4 if value < now else 0
        if value <= now or rng.random() < exp((now - value) / temp):
            state, now = trial, value
            if now < best:
                best, keep = now, state
        tally['gain', i] += gain
        tally['used', i] += 1
        if (r + 1) % 100 == 0:
            weight = [max(.1, .8 * w + .2 * tally['gain', j] / max(1, tally['used', j]))
                      for j, w in enumerate(weight)]
            tally.clear()
    return keep


def check(D, C, flows, state):
    """独立核对：每条业务首尾相接，每条光路不超载，没有空光路。"""
    ends, spare, route = state
    load = Counter()
    for d, (s, t, size) in flows.items():
        at = s
        for k in route[d]:
            u, v = ends[k]
            assert at in (u, v), (d, k)
            at = v if at == u else u
            load[k] += size
        assert at == t
    assert set(load) == set(ends) and all(x <= C and spare[k] == C - x for k, x in load.items())
    return 2 * len(ends)


def city_ports(v, C, flows):
    """城市 v 起落的总流量，以及至少要几个端口。"""
    load = sum(z for s, t, z in flows.values() if v in (s, t))
    return load, ceil(load / C)


def city_bound(cities, C, flows):
    """只看单座城市：每城端口数至少是（起落流量 / C）上取整；总数再凑成偶数。"""
    total = sum(city_ports(v, C, flows)[1] for v in cities)
    return total + total % 2


def groom_ilp(D, C, flows, new=100, time_limit=60):
    """整数规划：每条业务选弧，每对城市选光路条数。返回 (目标值, 各对的光路数, 目标下界, 是否已证明最优)。"""
    cities, names = list(D), list(flows)
    towns = {v: i for i, v in enumerate(cities)}
    arcs = [(u, v) for u in cities for v in cities if u != v]
    pairs = list(combinations(sorted(cities), 2))
    row_of = {p: i for i, p in enumerate(pairs)}
    n, m = len(names) * len(arcs), len(names) * len(cities)
    keep = lil_matrix((m, n + len(pairs)))                 # 每条业务在每座城市的进出平衡
    room = lil_matrix((len(pairs), n + len(pairs)))        # 每对城市之间的容量
    net = np.zeros(m)
    for i, d in enumerate(names):
        s, t, size = flows[d]
        net[i * len(cities) + towns[s]], net[i * len(cities) + towns[t]] = 1, -1
        for j, (u, v) in enumerate(arcs):
            k = i * len(arcs) + j
            keep[i * len(cities) + towns[u], k] = 1
            keep[i * len(cities) + towns[v], k] = -1
            room[row_of[tuple(sorted((u, v)))], k] = size
    for j in range(len(pairs)):
        room[j, n + j] = -C
    cost = np.array([0.0] * n + [new + D[u][v] for u, v in pairs])
    r = milp(cost, integrality=np.ones(n + len(pairs)), bounds=Bounds(0, [1] * n + [inf] * len(pairs)),
             constraints=[LinearConstraint(keep.tocsr(), net, net), LinearConstraint(room.tocsr(), -inf, 0)],
             options={'time_limit': time_limit})
    if r.x is None:                                        # 时限内没有找到可行解
        return inf, {}, r.mip_dual_bound, False
    lights = {p: round(r.x[n + j]) for j, p in enumerate(pairs) if r.x[n + j] > .5}
    return r.fun, lights, r.mip_dual_bound, r.status == 0
