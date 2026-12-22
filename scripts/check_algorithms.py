#!/usr/bin/env python3
"""在随机小实例上，把每个算法与穷举、整数规划或另一种算法对照。

python3 scripts/check_algorithms.py [--seeds N]    默认每组 60 个实例，约十秒
每组独立运行在自己的进程里；任何不一致都会报出实例的随机种子，方便重现。
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from heapq import heappop, heappush
from itertools import combinations, permutations, product
from math import inf, isclose
import random
import sys
from orbook import (bhk, colgen, disjoint, groom, heaps, layered, ksp, labels, lagrangian, milp, multiobj, network, regen,
                    rwa, shortest, tours)
from orbook.graph import arcs, edge, edges_of, length, simple_paths, undirected


def graph(rng, n=6, p=.6, high=9):
    """连通的随机无向图：先随机生成树，再按概率加边。节点用字母，便于对照。"""
    names = 'ABCDEFGH'[:n]
    E = {edge(names[rng.randrange(i)], names[i]): rng.randint(1, high) for i in range(1, n)}
    for e in combinations(names, 2):
        if e not in E and rng.random() < p:
            E[e] = rng.randint(1, high)
    return undirected(E)


def check_shortest(rng):
    g = graph(rng)
    d, _, _ = shortest.dijkstra(g, 'A')
    b, _ = shortest.bellman_ford(g, 'A')[:2]
    assert all(d[v] == b[v] for v in g)
    paths = sorted(length(g, p) for p in simple_paths(g, 'A', 'F'))
    assert d['F'] == paths[0]
    h = {v: .8 * x for v, x in shortest.dijkstra(g, 'F')[0].items()}      # 不高估且一致
    assert shortest.astar(g, 'A', 'F', h.__getitem__)[0]['F'] == paths[0]
    K = rng.randint(1, 8)
    got = [length(g, p) for p in ksp.yen(g, 'A', 'F', K)]
    assert got == paths[:K]


def check_heaps(rng):
    g = network.grid_graph(9, 9, seed=rng.random())
    want = shortest.dijkstra(g, 0)[0]
    for q in (heaps.DHeap(2), heaps.DHeap(4), heaps.LazyHeap(), heaps.PairingHeap(), heaps.BucketQueue(20)):
        assert heaps.dijkstra_with(q, g, 0)[0] == want


def check_disjoint(rng):
    g = graph(rng, p=.35)
    paths = list(simple_paths(g, 'A', 'F'))
    pairs = [(length(g, p) + length(g, q), p, q) for p, q in combinations(paths, 2)]
    edge_free = min((x[0] for x in pairs if not set(edges_of(x[1])) & set(edges_of(x[2]))), default=inf)
    node_free = min((x[0] for x in pairs if not set(x[1][1:-1]) & set(x[2][1:-1])), default=inf)
    assert disjoint.bhandari(g, 'A', 'F')[0] == edge_free
    assert disjoint.suurballe(g, 'A', 'F')[0] == edge_free
    assert disjoint.node_disjoint(g, 'A', 'F')[0] == node_free
    assert disjoint.greedy_pair(g, 'A', 'F')[0] >= edge_free


def check_labels(rng):
    g = graph(rng)
    c = undirected({(u, v): rng.randint(1, 9) for u in g for v in g[u] if u < v})
    pts = sorted({(length(c, p), length(g, p)) for p in simple_paths(g, 'A', 'F')})
    front = [p for p in pts if not any(q != p and labels.dominates(q, p) for q in pts)]
    assert multiobj.pareto(pts) == front == multiobj.fronts(pts)[0]
    assert [(a, b) for a, b, _ in multiobj.epsilon_front(c, g, 'A', 'F')] == front
    limit = rng.randint(front[-1][1], pts[-1][1] + front[0][1])
    best = min(p for p in pts if p[1] <= limit)
    h = shortest.dijkstra(g, 'F')[0]
    assert labels.rcsp(c, g, 'A', 'F', limit)[0][:2] == best == labels.rcsp(c, g, 'A', 'F', limit, h)[0][:2]
    bound = lagrangian.larac(c, g, 'A', 'F', limit)[0]                     # 与四百个乘子逐个比较
    grid = max(min(a + x / 40 * (b - limit) for a, b in pts) for x in range(400))
    assert grid - 1e-9 <= bound <= best[0] + 1e-9


def check_bhk(rng):
    g = graph(rng)
    D, _ = bhk.closure(g)
    must = tuple(rng.sample('BCDE', rng.randint(1, 4)))
    want = min(sum(D[u][v] for u, v in arcs(('A', *o, 'F'))) for o in permutations(must))
    assert bhk.bhk(D, 'A', 'F', must)[0] == want == bhk.mask_dijkstra(g, 'A', 'F', must)[0]
    best = tours.best_tour(D)[0]
    assert bhk.bhk_tour(D, 'A')[0] == best
    start = ('A', *rng.sample('BCDEF', 5))
    for moves in (tours.swap_moves, tours.two_opt_moves, tours.relocate_moves):
        assert best <= tours.descend(D, start, moves)[0] <= tours.tour_length(D, start)
    assert tours.tabu_search(D, start, 30, 2)[0] >= best
    idx = {v: i for i, v in enumerate(D)}
    M = [[D[u][v] for v in idx] for u in idx]
    assert lagrangian.one_tree_bound(M, best + 5, rounds=60) <= best + 1e-6
    value, tour, _ = tours.alns(M, tuple(range(6)), 60, rng, q=(1, 3))
    assert value == tours.tour_length(M, tour) >= best and sorted(tour) == list(range(6))


def check_rwa(rng):
    g, W = graph(rng, n=5, p=.4), rng.randint(1, 2)
    dem = {f'd{i}': tuple(rng.sample('ABCDE', 2)) for i in range(5)}
    total, lost, plan, _ = milp.rwa_ilp(g, dem, W)
    best = total + 100 * lost
    rwa.verify(g, dem, plan, W)
    bound = colgen.column_generation(g, dem, W)[0]
    dual = lagrangian.capacity_dual(g, dem, W, lambda k: 2 / k ** .5, 40)[0]
    assert bound <= best + 1e-6                                           # 列生成是下界
    assert lost or dual <= best + 1e-6                                    # 无拒绝时对偶界同样有效
    R = rwa.candidate_routes(g, dem, 6)
    base, _ = rwa.ksp_first_fit(g, R, W, list(dem))
    s1, p1, _ = rwa.order_search(g, dem, R, W, list(dem), 40, rng)
    s2, p2 = rwa.rwa_alns(g, dem, R, W, base, 60, rng, q=(1, 3))
    for p in (base, p1, p2):
        rwa.verify(g, dem, p, W)
        n, l = rwa.summary(g, dem, p)
        assert 100 * n + l >= best
    assert s1 <= rwa.summary(g, dem, base)
    width = {d: rng.randint(1, 3) for d in dem}                           # RSA：连续频隙
    plan, _ = rwa.ksp_first_fit(g, R, 6, list(dem), width)
    rwa.verify(g, dem, plan, 6, width)


def replay(adj, free, path, reach, regen, price=1):
    """逐步核对一条光路，返回它的代价。"""
    seg = cost = 0
    cities = layered.physical(path)
    assert len(set(cities)) == len(cities)
    for (u, w), (v, x) in zip(path, path[1:]):
        if u == v:
            assert u in regen
            seg, cost = 0, cost + price
        else:
            assert w == x and free[edge(u, v)] >> w & 1
            seg, cost = seg + adj[u][v], cost + adj[u][v]
        assert seg <= reach
    return cost


def shortcut(adj, free, W, s, t, reach, regen, price=1):
    """常见的错误写法：不许走回头路，支配时却只比代价和长度。第 23 章的练习用到它。"""
    heap, tick, kept = [(0, w, 0, ((s, w),)) for w in range(W)], W, {}
    while heap:
        c, _, seg, path = heappop(heap)
        v, w = path[-1]
        if v == t:
            return c
        if any(labels.dominates(o, (c, seg)) for o in kept.get((v, w), ())):
            continue
        kept.setdefault((v, w), []).append((c, seg))
        moves = [(c + l, seg + l, (u, w)) for u, l in adj[v].items()
                 if free[edge(v, u)] >> w & 1 and seg + l <= reach and all(u != x for x, _ in path)]
        if v in regen and v != s and path[-2][0] != v:
            moves += [(c + price, 0, (v, x)) for x in range(W)]
        for c2, s2, q in moves:
            tick += 1
            heappush(heap, (c2, tick, s2, path + (q,)))
    return inf


def check_layered(rng):
    g, W = graph(rng), rng.randint(1, 3)
    free = {edge(u, v): rng.randrange(1 << W) for u in g for v in g[u]}
    reach = rng.choice([inf, rng.randint(6, 20)])
    regen = tuple(v for v in 'BCDE' if rng.random() < .5)
    must = tuple(rng.sample('BCDE', rng.randint(1, 2)))
    paths, loose = list(simple_paths(g, 'A', 'F')), False
    for R in ((), regen):
        cost = {p: rwa.light_cost(g, free, p, reach, R) for p in paths}
        linked = layered.components(g, free, W, R)('A', 'F')
        for M in ((), must):                                              # 单条业务：精确
            want = min((c for p, c in cost.items() if set(M) <= set(p)), default=inf)
            got, path = layered.layered_route(g, free, W, 'A', 'F', reach, R, must=M)
            assert got == want and (linked or got == inf)                 # 不连通则必无解
            assert path is None or replay(g, free, path, reach, R) == got and set(M) <= set(layered.physical(path))
        loose |= bool(R) and shortcut(g, free, W, 'A', 'F', reach, R) != min(cost.values(), default=inf)
        want = min((cost[p] + cost[q] for p, q in combinations(paths, 2) if not set(edges_of(p)) & set(edges_of(q))), default=inf)
        got, one, two = layered.layered_pair(g, free, W, 'A', 'F', reach=reach, regen=R)
        assert got == want                                                # 主备分离：精确
        if one:
            assert replay(g, free, one, reach, R) + replay(g, free, two, reach, R) == got
            assert not set(edges_of(layered.physical(one))) & set(edges_of(layered.physical(two)))
    return loose


def check_regen(rng):
    g = graph(rng, n=5)
    longest = max(w for n in g.values() for w in n.values())
    reach, room = rng.randint(longest, longest + 8), rwa.free_table(g, 1)
    pairs = [tuple(rng.sample('ABCDE', 2)) for _ in range(3)]
    for p in simple_paths(g, *pairs[0]):                                  # 再生次数与独立穷举相同
        assert length(g, p) + len(regen.stops(g, p, reach)[0]) == rwa.light_cost(g, room, p, reach, g)
    choices = [regen.options(g, s, t, reach)[:12] for s, t in pairs]
    if not all(choices):
        return
    best = inf
    for plan in product(*choices):                                        # 逐城、逐故障直接数
        need = sum(max([sum((v in a) + (v in b and f in edges_of(p)) for p, _, a, b in plan)
                        for f in edges_of_all(g)]) for v in g)
        assert need == sum(regen.regen_count(plan).values()) <= sum(regen.regen_count(plan, False).values())
        best = min(best, 100 * need + sum(length(g, p) + length(g, q) for p, q, _, _ in plan))
    value, plan = regen.share_ilp(g, choices)
    assert isclose(value, best) and regen.share_ilp(g, choices, relax=True)[0] <= best + 1e-6


def edges_of_all(g):
    return sorted({edge(u, v) for u in g for v in g[u]})


def check_groom(rng):
    D, C = bhk.closure(graph(rng, n=5))[0], rng.randint(3, 5)
    flows = {i: (*rng.sample('ABCDE', 2), rng.randint(1, 3)) for i in range(5)}
    plans = [groom.direct(D, C, flows), groom.greedy(D, C, flows)]
    plans.append(groom.groom_alns(D, C, flows, plans[1], 150, rng, q=(1, 4), toll=rng.choice((0, 1))))
    value, lights, _, proved = groom.groom_ilp(D, C, flows)
    assert proved and groom.city_bound(D, C, flows) <= 2 * sum(lights.values())
    for p in plans:
        groom.check(D, C, flows, p)
        assert groom.score(D, p[0]) >= value - 1e-6
    assert groom.score(D, plans[2][0]) <= groom.score(D, plans[1][0])


def check_book(_):
    """书中主例子：表格用的追踪代码与算法库给出同样的结果。"""
    import tables
    L, W = network.L, network.W
    free = tables.layered_state()
    for reach, spots, cost in [(13, 'BE', 1), (13, '', 1), (inf, 'BE', 1), (13, 'BE', 5)]:
        a = layered.layered_route(L, free, W, 'A', 'F', reach, tuple(spots), cost)
        rows, path = tables.layered_trace(reach, tuple(spots), cost)
        assert a[1] == path
    direct, greedy, after = tables.flow_plans()                            # 第 24 章的小例子
    D, flows = bhk.closure(L)[0], network.FLOWS
    assert [groom.check(D, network.CAP, flows, s) for s in (direct, greedy, after)] == [16, 14, 12]
    wrong = tuple(dict(x) for x in greedy)
    groom.remove(wrong, flows, ['f3', 'f6'])
    for d in ('f3', 'f6'):                                                 # 装的次序颠倒，回到 14
        groom.insert(D, network.CAP, *wrong, d, flows[d])
    assert groom.check(D, network.CAP, flows, wrong) == 14 and ('C', 'F') in wrong[0].values()
    _, best, choices = tables.regen_plans()
    price = lambda o: 100 * sum(regen.regen_count(o).values()) + sum(length(L, x[0]) + length(L, x[1]) for x in o)
    costs = [price(o) for o in product(*choices)]
    assert min(costs) == price(best) == 260 and costs.count(260) == 1      # 最优且唯一
    trap = tables.TRAP
    room = rwa.free_table(trap, 1)
    assert layered.layered_route(trap, room, 1, 'S', 'T', 6, ('M',))[0] == 11
    assert shortcut(trap, room, 1, 'S', 'T', 6, ('M',)) == inf             # 错误写法报告无解
    assert milp.rwa_ilp(L, network.DEMANDS, W)[:2] == (53, 0)
    assert isclose(colgen.column_generation(L, network.DEMANDS, W)[0], 53)


GROUPS = {'最短路与 K 短路': check_shortest, '五种堆': check_heaps, '分离路径': check_disjoint, '多标签与多目标': check_labels,
          'BHK 与巡回启发式': check_bhk, 'RWA、RSA 与下界': check_rwa, '分层图搜索': check_layered,
          '再生器共用': check_regen, '端口优化': check_groom, '书中主例子': check_book}


def run(job):
    name, seeds = job
    odd = 0
    for seed in range(1 if name == '书中主例子' else seeds):
        try:
            odd += bool(GROUPS[name](random.Random(seed)))
        except AssertionError as e:
            return name, f'种子 {seed} 不一致 {e}', True
    return name, f'通过' + (f'（另有 {odd} 个实例中，只比代价和长度的写法得不到最优，与正文说法一致）' if odd else ''), False


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=60)
    args = ap.parse_args()
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(run, [(n, args.seeds) for n in GROUPS]))
    for name, message, _ in results:
        print(f'{name}：{message}')
    sys.exit(any(bad for *_, bad in results))
