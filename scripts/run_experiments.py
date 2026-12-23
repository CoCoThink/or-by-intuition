#!/usr/bin/env python3
"""放大实验：结果只含确定的数值（固定种子），写入 book/data/experiments.json。

python3 scripts/run_experiments.py            # 重跑并写入
python3 scripts/run_experiments.py --check    # 重跑并与已记录的结果比对
各组互不依赖，用多进程并行，总耗时约半分钟。计时数据另见 heap_bench.cpp。
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import combinations
import json
from math import inf
from pathlib import Path
import random
from orbook import (bhk, colgen, convex, cuts, flows, groom, heaps, layered, ksp, lagrangian, mdp, modeling, network, queues,
                    regen, rwa, schedule, shortest, simplex, stock, tours, trees)
from orbook.graph import edges_of, length, simple_paths, undirected

OUT = Path(__file__).resolve().parents[1] / 'book/data/experiments.json'
NSF = network.NSF


def heap_counts():
    """200×200 网格上的队列操作次数，与机器无关。"""
    g = network.grid_graph(200, 200)
    out, ref = {}, None
    for name, q in [('二叉堆', heaps.DHeap(2)), ('四叉堆', heaps.DHeap(4)), ('八叉堆', heaps.DHeap(8)),
                    ('配对堆', heaps.PairingHeap()), ('惰性二叉堆', heaps.LazyHeap()),
                    ('桶队列', heaps.BucketQueue(20))]:
        dist, ops = heaps.dijkstra_with(q, g, 0)
        ref = ref or dist
        assert dist == ref
        out[name] = dict(ops=ops, compares=getattr(q, 'compares', None), moves=getattr(q, 'moves', None),
                         stale=getattr(q, 'stale', None), scans=getattr(q, 'scans', None))
    return out


def astar_counts():
    """200×200 网格：同一对端点，换不同的下界，看出堆节点数。"""
    n, out = 200, {}
    for low, high in [(1, 20), (10, 20), (18, 20)]:
        g = network.grid_graph(n, n, seed=5, low=low, high=high)
        s, t = 60 * n + 60, 140 * n + 140
        man = lambda v: low * (abs(v // n - t // n) + abs(v % n - t % n))
        d0, _, o0 = shortest.dijkstra(g, s, t)
        d1, _, o1 = shortest.astar(g, s, t, man)
        d2, _, o2 = shortest.astar(g, s, t, lambda v: 1.5 * man(v))
        assert d0[t] == d1[t]
        out[f'{low}–{high}'] = dict(best=d0[t], dijkstra=len(o0), astar=len(o1), weighted=len(o2), weighted_len=d2[t])
    return out


def ksp_stats():
    """NSFNET 上前 K 条短路有多像：与最短路共用链路的比例。"""
    nodes, rows = sorted(NSF), {}
    for K in (2, 3, 5, 8):
        share, stretch = [], []
        for i, s in enumerate(nodes):
            for t in nodes[i + 1:]:
                ps = ksp.yen(NSF, s, t, K)
                base = set(edges_of(ps[0]))
                for p in ps[1:]:
                    share.append(len(base & set(edges_of(p))) > 0)
                stretch.append(length(NSF, ps[-1]) / length(NSF, ps[0]))
        rows[K] = dict(share=sum(share) / len(share), stretch=sum(stretch) / len(stretch))
    count = sum(1 for _ in simple_paths(NSF, 1, 14))
    return dict(rows=rows, simple_1_14=count)


def tour_nsf():
    D, _ = bhk.closure(NSF)
    opt, best = bhk.bhk_tour(D, 1)
    t = tours.nn_tour(D, 1)
    out = dict(opt=opt, tour=best, nn=tours.tour_length(D, t))
    for name, m in [('swap', tours.swap_moves), ('relocate', tours.relocate_moves), ('two_opt', tours.two_opt_moves)]:
        v, _, h = tours.descend(D, t, m)
        out[name] = [v, len(h) - 1]
    return out


def tour_60():
    _, D = network.random_points()
    nn = tours.nn_tour(D, 0)
    f = tours.fast_two_opt(D, nn)
    rng, multi = random.Random(1), []
    for _ in range(100):
        s = list(range(60))
        rng.shuffle(s)
        multi.append(tours.tour_length(D, tours.fast_two_opt(D, tuple(s))))
    out = dict(nn=tours.tour_length(D, nn), two_opt=tours.tour_length(D, f), multi_best=min(multi),
               multi_mean=sum(multi) / 100, multi_worst=max(multi))
    out['anneal'] = [tours.anneal(D, nn, 200000, 50, .5, random.Random(i))[0] for i in range(5)]
    out['tabu'] = {ten: tours.tabu_two_opt(D, f, 400, ten, random.Random(1))[0] for ten in (0, 3, 8, 15, 30, 60)}
    out['tabu_trace'] = tours.tabu_two_opt(D, f, 400, 15, random.Random(1))[2][:201]
    out['bound'] = lagrangian.one_tree_bound(D, 632)
    return out


def tour_60_alns(setting):
    _, D = network.random_points()
    f = tours.fast_two_opt(D, tours.nn_tour(D, 0))
    q, T0, T1 = setting
    runs = [tours.alns(D, f, 2000, random.Random(i), q=q, T0=T0, T1=T1) for i in range(5)]
    return dict(q=q, T0=T0, T1=T1, best=[r[0] for r in runs],
                log=[[k, b, wd, wr] for k, b, wd, wr in runs[0][2]])


def rwa_case(case):
    n, W = case
    dem = network.nsf_demands(n)
    M = 100
    value, mu, _, rows = colgen.column_generation(NSF, dem, W, M)
    out = dict(n=n, W=W, bound=value, rounds=rows, priced=sum(v > 1e-6 for v in mu.values()))
    ks = {}
    for K in (1, 2, 3, 5, 8):
        R = rwa.candidate_routes(NSF, dem, K)
        arrive, _ = rwa.ksp_first_fit(NSF, R, W, list(dem))
        short, _ = rwa.ksp_first_fit(NSF, R, W, sorted(dem, key=lambda d: R[d][0][0]))
        far, _ = rwa.ksp_first_fit(NSF, R, W, sorted(dem, key=lambda d: -R[d][0][0]))
        ks[K] = [rwa.summary(NSF, dem, p) for p in (arrive, short, far)]
    out['ksp'] = ks
    R = rwa.candidate_routes(NSF, dem, 5)
    base, free = rwa.ksp_first_fit(NSF, R, W, list(dem))
    patched = {d: (rwa.length(NSF, p), p) for d, (p, _) in base.items()}
    for d in dem:                            # 用分层图搜索给首次命中的结果补漏
        if d not in patched:
            c, path = layered.layered_route(NSF, free, W, *dem[d])
            if path:
                layered.occupy_layers(free, path)
                patched[d] = (c, path)
    out['patched'] = [n - len(patched), sum(c for c, _ in patched.values())]
    s, p, _ = rwa.order_search(NSF, dem, R, W, list(dem), 500, random.Random(1))
    rwa.verify(NSF, dem, p, W)
    out['order'] = s
    out['alns'] = []
    for seed in (1, 2, 3):
        s, p = rwa.rwa_alns(NSF, dem, R, W, base, 4000, random.Random(seed))
        rwa.verify(NSF, dem, p, W)
        out['alns'].append(s)
    out['layered'] = {}
    for name, reg in [('无再生', ()), ('4、6、9 可再生', (4, 6, 9))]:
        plan, _, made = layered.layered_online(NSF, dem, W, list(dem), regen=reg)
        out['layered'][name] = [n - len(plan), sum(c for c, _ in plan.values()), made]
    return out


def reach_case(reach):
    """有传输距离上限时：KSP 路线只收不超长的候选，分层图搜索可在 4、6、9 再生。"""
    dem, W = network.nsf_demands(100), 16
    R = rwa.candidate_routes(NSF, dem, 5)
    short = {d: [(l, p) for l, p in ps if l <= reach] for d, ps in R.items()}
    plan, _ = rwa.ksp_first_fit(NSF, short, W, list(dem))
    none, _, _ = layered.layered_online(NSF, dem, W, list(dem), reach=reach)
    regen, _, _ = layered.layered_online(NSF, dem, W, list(dem), reach=reach, regen=(4, 6, 9))
    return dict(reach=reach, impossible=sum(not v for v in short.values()), ksp=100 - len(plan),
                layered=100 - len(none), layered_regen=100 - len(regen))


NEEDS = {'普通': {}, '限长 40，可再生': dict(reach=40, regen=(4, 6, 9)), '必经两座城市': {}, '主备分离': {}}


def complete_case(kind):
    """先放 80 条业务，再对全部 91 对节点各问一次：有没有解？谁找得到？有没有解由穷举判定。"""
    dem, W, rule, rng = network.nsf_demands(80), 16, NEEDS[kind], random.Random(3)
    _, free, _ = layered.layered_online(NSF, dem, W, list(dem))
    linked = layered.components(NSF, free, W, rule.get('regen', ()))
    out = dict(kind=kind, solvable=0, linked=0, layered=0, ksp={5: 0, 20: 0}, ksp_best={5: 0, 20: 0}, wasted=0)

    def cheapest(paths):
        cost = {p: rwa.light_cost(NSF, free, p, rule.get('reach', inf), rule.get('regen', ())) for p in paths}
        cost = {p: c for p, c in cost.items() if c < inf}
        if kind != '主备分离':
            return min(cost.values(), default=inf)
        used = {p: set(edges_of(p)) for p in cost}
        return min((cost[p] + cost[q] for p, q in combinations(cost, 2) if not used[p] & used[q]), default=inf)

    for s, t in combinations(NSF, 2):
        must = set(rng.sample([v for v in NSF if v not in (s, t)], 2)) if kind == '必经两座城市' else set()
        routes = sorted((p for p in simple_paths(NSF, s, t)), key=lambda p: length(NSF, p))
        best, info = cheapest([p for p in routes if must <= set(p)]), {}
        if kind == '主备分离':
            got = layered.layered_pair(NSF, free, W, s, t)[0]
        else:
            got = layered.layered_route(NSF, free, W, s, t, must=must, stats=info, **rule)[0]
        assert got == best, (kind, s, t)
        out['solvable'] += best < inf
        out['layered'] += got < inf
        out['linked'] += linked(s, t)
        out['wasted'] += info.get('made', 0) * (best == inf)
        for K in (5, 20):                    # 候选也允许在途中再生，比较才公平
            c = cheapest([p for p in ksp.yen(NSF, s, t, K) if must <= set(p)])
            out['ksp'][K] += c < inf
            out['ksp_best'][K] += c == best < inf
    return out


def scale_case(case):
    """随机平面网，16 个波长，单段最长 60，五分之一的城市可再生；40 条业务逐条开通。"""
    n, seed = case
    net, W, rng = network.planar_net(n, seed), 16, random.Random(2)
    dem = [tuple(rng.sample(range(n), 2)) for _ in range(40)]
    regen = tuple(rng.sample(range(n), n // 5))
    free, made, rounds, lost, every = rwa.free_table(net, W), [], 0, 0, []
    bit = {v: 1 << i for i, v in enumerate(net)}
    for s, t in dem:
        info = {}
        cost, path = layered.layered_route(net, free, W, s, t, 60, regen, stats=info)
        if n == 50:                          # 对照：一开始就把所有城市都当作要紧
            c, _, k = layered.layer_search(net, free, W, s, t, 60, regen, 1, bit, 0, -1)
            assert c == cost
            every.append(k)
        if path:
            layered.occupy_layers(free, path)
        lost += path is None
        made.append(info['made'])
        rounds = max(rounds, info['rounds'])
    return dict(n=n, seed=seed, made=made, rounds=rounds, lost=lost, every=max(every, default=None))


def regen_case(reach):
    """NSFNET，40 条带保护的业务：备用再生器专用、共用、联合选路各要几台。"""
    dem = network.nsf_demands(40)
    choices = [regen.options(NSF, s, t, reach, limit=6, pool=12) for s, t in dem.values()]
    first = [c[0] for c in choices]
    value, best = regen.share_ilp(NSF, choices)
    count = lambda plan, share=True: sum(regen.regen_count(plan, share).values())
    span = lambda plan: sum(length(NSF, o[0]) + length(NSF, o[1]) for o in plan)
    return dict(reach=reach, own=count(first, False), shared=count(first), joint=count(best),
                span=span(first), joint_span=span(best), options=sum(map(len, choices)),
                relaxed=regen.share_ilp(NSF, choices, relax=True)[0], value=value)


GROOM_SIZES = (100, 200, 300)


def port_flows(n):
    """n 条小流量，两端与 nsf_demands 相同，大小 1 到 4。"""
    rng = random.Random(5)
    return {d: (s, t, rng.randint(1, 4)) for d, (s, t) in network.nsf_demands(n).items()}


def groom_case(case):
    """NSFNET，光路容量 10：直达、贪心、ALNS 各用多少端口；toll=0 表示搭车免费。"""
    n, toll, seed = case
    D, flows = bhk.closure(NSF)[0], port_flows(n)
    start = groom.greedy(D, 10, flows, toll)
    plan = groom.groom_alns(D, 10, flows, start, 10000, random.Random(seed), toll=toll)
    lights = plan[0]
    placed, _, _ = layered.layered_online(NSF, lights, 16, list(lights))
    return dict(n=n, toll=toll, seed=seed, direct=groom.check(D, 10, flows, groom.direct(D, 10, flows)),
                greedy=groom.check(D, 10, flows, start), alns=groom.check(D, 10, flows, plan),
                bound=groom.city_bound(NSF, 10, flows), lost=len(lights) - len(placed),
                rides=sum(map(len, plan[2].values())) / n)


def groom_small(seed):
    """六城网，随机八条小流量：ALNS 与整数规划的最优值对照。"""
    D, rng = bhk.closure(network.L)[0], random.Random(seed)
    flows = {i: (*rng.sample('ABCDEF', 2), rng.randint(1, 3)) for i in range(8)}
    plan = groom.groom_alns(D, 4, flows, groom.greedy(D, 4, flows), 1000, random.Random(1), q=(2, 5))
    _, lights, _, proved = groom.groom_ilp(D, 4, flows)
    assert proved
    return dict(seed=seed, alns=groom.check(D, 4, flows, plan), best=2 * sum(lights.values()),
                bound=groom.city_bound(D, 4, flows))


def rsa_case(K):
    """RSA：每光纤 64 槽，业务需 2–4 槽；首次命中。"""
    dem = network.nsf_demands(100)
    rng = random.Random(2)
    width = {d: rng.randint(2, 4) for d in dem}
    R = rwa.candidate_routes(NSF, dem, K)
    out = []
    for order in (list(dem), sorted(dem, key=lambda d: (-width[d], R[d][0][0])), sorted(dem, key=lambda d: width[d] * R[d][0][0])):
        plan, _ = rwa.ksp_first_fit(NSF, R, 64, order, width)
        rwa.verify(NSF, dem, plan, 64, width)
        out.append([100 - len(plan), sum(width[d] for d in dem if d not in plan)])
    return dict(K=K, total=sum(width.values()), rows=out)


def simplex_steps():
    """单纯形法走几步：随机例子的平均与最多，以及 Klee–Minty 的特制例子。"""
    rows = []
    for n in (5, 10, 20, 30):
        rng, steps = random.Random(1), []
        for _ in range(20):
            c = [rng.randint(1, 20) for _ in range(n)]
            A = [[rng.randint(1, 20) for _ in range(n)] for _ in range(n)]
            b = [rng.randint(50, 200) * n // 5 for _ in range(n)]
            steps.append(len(simplex.simplex(*simplex.dictionary(c, A, b))))
        rows.append([n, sum(steps) / 20, max(steps)])
    cube = {}
    for n in (3, 5, 8, 10):                  # max Σ10^(n−j)x_j，2Σ_{j<i}10^(i−j)x_j + x_i <= 100^(i−1)
        A = [[2 * 10 ** (i - j) if j < i else int(i == j) for j in range(n)] for i in range(n)]
        d = simplex.dictionary([10 ** (n - 1 - j) for j in range(n)], A, [100 ** i for i in range(n)])
        cube[n] = len(simplex.simplex(*d))
    return dict(random=rows, cube=cube)


def link_prices():
    """100 条业务：三条有价格的链路各加 1 到 8 个波长，下界实际降多少。"""
    dem, links = network.nsf_demands(100), list(network.NSF_LENGTH)
    base, mu, _, _ = colgen.column_generation(NSF, dem, 16)
    room = lambda e, k: {x: 16 + k * (x == e) for x in links}
    return [dict(link=e, price=mu[e], saved=[base - colgen.column_generation(NSF, dem, room(e, k))[0] for k in (1, 2, 4, 8)])
            for e in links if mu[e] > 1e-6]


def cover_nets():
    """100 座城市的随机平面网，每座城市 30 以内要有一座站：贪心、最优、线性松弛。"""
    out = []
    for seed in (1, 2, 3):
        D = bhk.closure(network.planar_net(100, seed))[0]
        reach, fee = {u: {v for v in D if D[u][v] <= 30} for u in D}, {u: 1 for u in D}
        out.append(dict(seed=seed, greedy=modeling.greedy_cover(reach, fee)[0], best=modeling.cover(reach, fee)[0],
                        relaxed=modeling.cover(reach, fee, True)[0], largest=max(map(len, reach.values()))))
    return out


def tour_cuts():
    """断圈割逐轮收紧，以及沿最小生成树绕行的近似巡回。"""
    _, D = network.random_points()
    out = {}
    for name, M in (('nsf', bhk.closure(NSF)[0]), ('sixty', {i: dict(enumerate(r)) for i, r in enumerate(D)})):
        value, x, rows = cuts.subtour_bound(M)
        tree, tour = trees.tree_tour(M, next(iter(M)))
        out[name] = dict(first=rows[0][0], value=value, whole=all(abs(v - 1) < 1e-6 for v in x.values()),
                         rounds=len(rows), cuts=sum(len(c) for _, c in rows), tree=tree, walk=tours.tour_length(M, tour))
        if name == 'nsf':
            out[name]['rows'] = [[v, [sorted(S) for S in c]] for v, c in rows]
    return out


def fiber_cuts():
    """NSFNET 全部节点对：不共用光纤的路最多几条（等于最小割）。"""
    one = undirected({e: 1 for e in network.NSF_LENGTH})
    return Counter(flows.max_flow(one, s, t)[0] for s, t in combinations(sorted(NSF), 2))


def assign_scale():
    """随机工时 1 到 100 的指派：逐个挑最便宜的，与最优相比。"""
    out = []
    for n in (10, 50, 100):
        best = greedy = 0
        for seed in range(10):
            rng = random.Random(seed)
            c = [[rng.randint(1, 100) for _ in range(n)] for _ in range(n)]
            best += flows.assign(c)[0]
            greedy += flows.greedy_assign(c)[0]
        out.append([n, greedy / 10, best / 10])
    return out


def plan_simulation():
    """三点估计：按工期 12 到 14 天，公式与仿真各说有多大把握。"""
    return [[d, *schedule.simulate_plan(network.TASKS, network.GUESS, d, 20000, random.Random(1))] for d in (12, 13, 14)]


def team_gaps():
    """先长后短分给 3 队：20 个随机任务，与下界相比。"""
    out = []
    for n in (6, 10, 20, 40):
        rng, worst, total = random.Random(n), 0, 0
        for _ in range(100):
            t = [rng.randint(1, 20) for _ in range(n)]
            v, _, low = schedule.longest_first(t, 3)
            worst, total = max(worst, v / low - 1), total + v / low - 1
        out.append([n, total / 100, worst])
    return out


def split_flow():
    """NSFNET，100 条业务可以拆分，越挤越慢：Frank–Wolfe 的当前值与下界。"""
    size = network.NSF_LENGTH
    _, rows = convex.frank_wolfe(NSF, network.nsf_demands(100), lambda e, x: size[e] * x * (1 + x / 32),
                                 lambda e, x: size[e] * (1 + x / 16), 200)
    return [[k, *rows[k - 1]] for k in (1, 2, 5, 10, 50, 200)]


def stock_runs():
    """再订货点 46、批量 200：随时盘点与每天盘点一次，不断货的周期比例。"""
    return {name: [stock.simulate_stock(200, 46, 9, 4, 5000, random.Random(s), review) for s in (1, 2, 3)]
            for name, review in (('随时', 0), ('每天', 1))}


def queue_runs():
    """排队公式与仿真对照。"""
    vary, same = (lambda r: r.expovariate(1)), (lambda r: 1.0)
    run = lambda *a, **k: queues.simulate(*a, 200000, random.Random(1), **k)
    return dict(lost_vary=run(2, 1, vary)[0], lost_same=run(2, 1, same)[0],
                wait_vary=run(1, .8, vary, room=10 ** 9)[1], wait_same=run(1, .8, same, room=10 ** 9)[1])


def blocking_case(load):
    """NSFNET，16 个波长，业务随到随走：公式估算与四种仿真的拒绝率。"""
    run = lambda K, convert=False: queues.dynamic_blocking(NSF, 16, load, K, 40000, random.Random(1), convert=convert)
    return dict(load=load, formula=queues.fixed_point(NSF, 16, load), convert=run(1, True), k1=run(1), k3=run(3), k5=run(5))


def admission_case(W):
    """波长越多，该给贵的业务留几条；与来者不拒相比多收多少。"""
    moves = mdp.admission(W, network.OFFERS, network.LEAVE * 2 / W)
    _, rule, _ = mdp.value_iteration(moves, .9 ** (2 / W))
    every = {n: '贵＋便宜' if n < W else '都不接' for n in moves}
    return dict(W=W, keep=sum(a == '贵' for a in rule.values()), smart=mdp.long_run(moves, rule)[0],
                every=mdp.long_run(moves, every)[0])


ALNS_SETTINGS = [((3, 8), 5.0, .05), ((3, 8), 15.0, .3), ((4, 15), 15.0, .3)]


def run_all():
    with ProcessPoolExecutor(3) as pool:
        jobs = {'heap_counts': pool.submit(heap_counts), 'astar': pool.submit(astar_counts),
                'ksp': pool.submit(ksp_stats), 'tour_nsf': pool.submit(tour_nsf), 'tour_60': pool.submit(tour_60)}
        jobs.update({f.__name__: pool.submit(f) for f in (
            simplex_steps, link_prices, cover_nets, tour_cuts, fiber_cuts, assign_scale, plan_simulation, team_gaps,
            split_flow, stock_runs, queue_runs)})
        many = {'alns_60': [pool.submit(tour_60_alns, s) for s in ALNS_SETTINGS],
                'rwa': [pool.submit(rwa_case, c) for c in [(80, 16), (100, 16), (120, 16)]],
                'reach': [pool.submit(reach_case, r) for r in (30, 40, 60)],
                'complete': [pool.submit(complete_case, k) for k in NEEDS],
                'scale': [pool.submit(scale_case, (n, s)) for n in (50, 100, 200) for s in (1, 2, 3)],
                'regen': [pool.submit(regen_case, r) for r in (30, 40)],
                'groom': [pool.submit(groom_case, (n, *k)) for n in GROOM_SIZES for k in ((0, 1), (1, 1), (1, 2), (1, 3))],
                'groom_small': [pool.submit(groom_small, s) for s in range(10)],
                'rsa': [pool.submit(rsa_case, K) for K in (1, 3, 5)],
                'blocking': [pool.submit(blocking_case, load) for load in (40, 60, 80, 100, 120)],
                'admission': [pool.submit(admission_case, W) for W in (2, 4, 8, 16, 32)]}
        out = {k: f.result() for k, f in jobs.items()}
        out.update({k: [f.result() for f in fs] for k, fs in many.items()})
    return json.loads(json.dumps(out, ensure_ascii=False, default=float))


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) < 1e-6 * max(1, abs(a))
    return a == b


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    now = run_all()
    if args.check:
        old = json.loads(OUT.read_text())
        bad = [k for k in now if not close(now[k], old.get(k))]
        assert not bad, f'与记录不一致：{bad}'
        print(f'放大实验复现一致：{len(now)} 组')
    else:
        OUT.write_text(json.dumps(now, ensure_ascii=False, indent=1) + '\n')
        print(f'已写入 {OUT}')
