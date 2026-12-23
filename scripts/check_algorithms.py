#!/usr/bin/env python3
"""在随机小实例上，把每个算法与穷举、整数规划或另一种算法对照。

python3 scripts/check_algorithms.py [--seeds N]    默认每组 60 个实例，约十几秒
每组独立运行在自己的进程里；任何不一致都会报出实例的随机种子，方便重现。
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, permutations, product
from math import exp, factorial, inf, isclose
import random
import sys
import numpy as np
from scipy.optimize import linprog
from orbook import (bhk, colgen, convex, cuts, disjoint, dp, flows, games, groom, heaps, layered, ksp, labels, lagrangian,
                    mdp, milp, modeling, multiobj, network, queues, regen, rwa, schedule, shortest, simplex, stock, tours,
                    trees, uncertain)
from orbook.graph import arcs, edge, edges_of, length, simple_paths, undirected


def graph(rng, n=6, p=.6, high=9):
    """连通的随机无向图：先随机生成树，再按概率加边。节点用字母，便于对照。"""
    names = 'ABCDEFGH'[:n]
    E = {edge(names[rng.randrange(i)], names[i]): rng.randint(1, high) for i in range(1, n)}
    for e in combinations(names, 2):
        if e not in E and rng.random() < p:
            E[e] = rng.randint(1, high)
    return undirected(E)


def subsets(items, least=0):
    items = list(items)
    return [c for k in range(least, len(items) + 1) for c in combinations(items, k)]


def check_simplex(rng):
    """单纯形对照 HiGHS；价格、变动范围各自按定义重新求解；Gomory 割对照穷举。"""
    m, n = rng.randint(1, 4), rng.randint(1, 4)
    c = [rng.randint(-3, 9) for _ in range(n)]
    A = [[rng.randint(-2, 6) for _ in range(n)] for _ in range(m)]
    b = [rng.randint(-6, 20) for _ in range(m)]
    best = lambda c, b: linprog([-x for x in c], A_ub=A, b_ub=[float(x) for x in b])
    want = best(c, b)
    try:
        got = simplex.two_phase(c, A, b, bland=True)
    except ValueError:                                                    # 目标无界
        assert want.status == 3
    else:
        assert (got is None) == (want.status == 2)
        if got:
            goal, rows = got
            x = simplex.point(rows, [f'x{j + 1}' for j in range(n)])
            y = [-goal.get(f's{i + 1}', 0) for i in range(m)]
            assert goal[1] == sum(p * q for p, q in zip(c, x)) == sum(p * q for p, q in zip(b, y))
            assert isclose(goal[1], -want.fun, abs_tol=1e-6) and min(*x, *y) >= 0
            assert all(sum(A[i][j] * y[i] for i in range(m)) >= c[j] for j in range(n))      # 价格合规
            for i in range(m):                                            # 资源在范围内变动，价格不变
                for d in simplex.resource_range(rows, f's{i + 1}'):
                    if abs(d) < inf:
                        b2 = [v + (d if k == i else 0) for k, v in enumerate(b)]
                        assert isclose(-best(c, b2).fun, goal[1] + d * y[i], abs_tol=1e-6)
            for j in range(n):                                            # 利润在范围内变动，做法不变
                for d in simplex.profit_range(goal, rows, f'x{j + 1}'):
                    if abs(d) < inf:
                        c2 = [float(v + (d if k == j else 0)) for k, v in enumerate(c)]
                        assert isclose(-best(c2, b).fun, sum(p * q for p, q in zip(c2, x)), abs_tol=1e-6)
    A2, b2 = [[rng.randint(1, 6) for _ in range(2)] for _ in range(2)], [rng.randint(5, 20) for _ in range(2)]
    c2 = [rng.randint(1, 9) for _ in range(2)]
    goal, rows = simplex.two_phase(c2, A2, b2)
    simplex.gomory(goal, rows)
    grid = [p for p in product(range(21), repeat=2) if all(a[0] * p[0] + a[1] * p[1] <= r for a, r in zip(A2, b2))]
    assert goal[1] == max(c2[0] * p + c2[1] * q for p, q in grid)


def check_modeling(rng):
    """覆盖、选址对照穷举；覆盖割、断圈割夹在松弛与最优之间。"""
    V = 'ABCDEF'
    reach = {u: {u, *rng.sample(V, 2)} for u in V}
    fee = {u: rng.randint(1, 9) for u in V}
    cost = lambda S: sum(fee[u] for u in S)
    want = min(cost(S) for S in subsets(V) if set().union(*(reach[u] for u in S)) == set(V))
    low = modeling.cover(reach, fee, relax=True)[0]
    most = max(map(len, reach.values()))
    got, chosen = modeling.greedy_cover(reach, fee)
    assert isclose(modeling.cover(reach, fee)[0], want) and low <= want + 1e-9 and got == cost(chosen)
    assert want <= got <= low * sum(1 / k for k in range(1, most + 1)) + 1e-6                # 贪心的保证
    D, open_fee = bhk.closure(graph(rng, n=5))[0], rng.randint(1, 15)
    want = min(open_fee * len(S) + sum(min(D[u][v] for u in S) for v in D) for S in subsets(D, 1))
    tight, loose = (modeling.facility(D, open_fee, t, relax=True)[0] for t in (True, False))
    assert isclose(modeling.facility(D, open_fee)[0], want) and isclose(modeling.facility(D, open_fee, False)[0], want)
    assert loose <= tight + 1e-6 and tight <= want + 1e-6
    width, gain = [rng.randint(2, 9) for _ in range(5)], [rng.randint(1, 20) for _ in range(5)]
    room = rng.randint(max(width), sum(width) - 1)
    rows = cuts.cover_cuts(width, gain, room)
    want = max(sum(gain[i] for i in S) for S in subsets(range(5)) if sum(width[i] for i in S) <= room)
    assert all(a[0] >= b[0] - 1e-9 for a, b in zip(rows, rows[1:])) and rows[-1][0] >= want - 1e-9
    assert dp.knapsack(width, gain, room)[0] == want == sum(gain[i] for i in dp.knapsack(width, gain, room)[1])
    D = bhk.closure(graph(rng))[0]
    low, x, _ = cuts.subtour_bound(D)
    best = tours.best_tour(D)[0]
    idx = list(D)
    M = [[D[u][v] for v in idx] for u in idx]
    assert lagrangian.one_tree_bound(M, best + 1, rounds=200) - 1e-6 <= low <= best + 1e-6
    for S in subsets(D, 1)[:-1]:                                          # 任何一组城市都有两条边通向外面
        assert sum(v for (a, b), v in x.items() if (a in S) != (b in S)) >= 2 - 1e-5


def check_trees(rng):
    g = graph(rng, p=.5)
    E = {(u, v): w for u in g for v, w in g[u].items() if u < v}
    def joined(T):                                                        # 不用并查集，另写一遍连通性
        seen, todo = {'A'}, ['A']
        while todo:
            u = todo.pop()
            for a, b in T:
                for x, y in ((a, b), (b, a)):
                    if x == u and y not in seen:
                        seen.add(y)
                        todo.append(y)
        return len(seen) == len(g)
    want = min(sum(E[e] for e in T) for T in combinations(E, len(g) - 1) if joined(T))
    assert trees.kruskal(g, E)[0] == want == trees.prim(g, 'A')[0] and joined(trees.tree_edges(g, E))
    D = bhk.closure(g)[0]
    tree, tour = trees.tree_tour(D, 'A')
    assert sorted(tour) == sorted(D) and tree <= tours.best_tour(D)[0] <= tours.tour_length(D, tour) <= 2 * tree
    odd = {v for v in g if len(g[v]) % 2}                                 # 巡线：重走哪些光缆，直接枚举
    if len(E) <= 11:
        even = [S for S in subsets(E) if {v for v in g if sum(v in e for e in S) % 2} == odd]
        assert flows.postman(g, D)[0] == sum(E.values()) + min(sum(E[e] for e in S) for S in even)


def check_flows(rng):
    g = graph(rng)
    cap = {u: {v: rng.randint(0, 6) for v in g[u]} for u in g}
    total, rows, room = flows.max_flow(cap, 'A', 'F')
    cut = lambda S: sum(c for u in S for v, c in cap[u].items() if v not in S)
    assert total == sum(x for _, x in rows) == min(cut({'A', *S}) for S in subsets('BCDE'))
    side, links = flows.min_cut(cap, room, 'A')
    assert cut(side) == total == sum(cap[u][v] for u, v in links)
    price = {(u, v): (cap[u][v], rng.randint(1, 9)) for u in g for v in g[u]}               # 最小费用流
    need = rng.randint(0, total)
    A = [[(a == v) - (b == v) for a, b in price] for v in g if v != 'F']
    want = linprog([w for _, w in price.values()], A_eq=A, b_eq=[need * (v == 'A') for v in g if v != 'F'],
                   bounds=[(0, c) for c, _ in price.values()])
    sent, paid, flow, _ = flows.min_cost_flow(price, 'A', 'F', need)
    assert sent == need and isclose(paid, want.fun, abs_tol=1e-6)
    assert paid == sum(price[a][1] * x for a, x in flow.items()) and all(0 <= x <= price[a][0] for a, x in flow.items())
    two = {(u, v): (1, l) for u in g for v, l in g[u].items()}             # 每根光纤容量 1、送 2 单位，就是最短的一对分离路
    sent, paid, *_ = flows.min_cost_flow(two, 'A', 'F', 2)
    assert (paid if sent == 2 else inf) == disjoint.bhandari(g, 'A', 'F')[0]
    supply = {i: rng.randint(1, 9) for i in 'XYZ'}                         # 运输：供给有余
    demand = dict(zip('PQR', (rng.randint(0, 5) for _ in range(3))))
    while sum(demand.values()) > sum(supply.values()):
        demand[max(demand, key=demand.get)] -= 1
    cost = {i: {j: rng.randint(1, 9) for j in demand} for i in supply}
    cells = list(product(supply, demand))
    want = linprog([cost[i][j] for i, j in cells], A_ub=[[i == k for i, _ in cells] for k in supply], b_ub=list(supply.values()),
                   A_eq=[[j == k for _, j in cells] for k in demand], b_eq=list(demand.values()))
    paid, plan, _ = flows.transport(cost, supply, demand)
    assert isclose(paid, want.fun, abs_tol=1e-6) and paid == sum(cost[i][j] * x for (i, j), x in plan.items())
    for start in (flows.cheapest_cell, flows.vogel):                      # 两种起点都送得满，都不会更省
        value, plan = start(cost, supply, demand)
        assert paid <= value and all(sum(x for (_, k), x in plan.items() if k == j) == d for j, d in demand.items())
    n = rng.randint(1, 6)                                                 # 指派：连价格一起核对
    M = [[rng.randint(0, 20) for _ in range(n)] for _ in range(n)]
    value, job, row, col = flows.assign(M)
    assert value == min(sum(M[i][p[i]] for i in range(n)) for p in permutations(range(n))) == sum(row) + sum(col)
    assert all(M[i][j] >= row[i] + col[j] for i in range(n) for j in range(n)) and sorted(job) == list(range(n))
    assert flows.greedy_assign(M)[0] >= value


def check_schedule(rng):
    names = 'abcdef'
    tasks = {j: (rng.randint(1, 9), ''.join(i for i in names[:k] if rng.random() < .4)) for k, j in enumerate(names)}
    total, early, late = schedule.critical_path(tasks)
    chain = lambda S: all(i in tasks[j][1] for i, j in zip(S, S[1:]))
    chains = [S for S in subsets(names, 1) if chain(S)]
    days = lambda S: sum(tasks[j][0] for j in S)
    assert total == max(map(days, chains))                                # 工期等于最长的一串
    for j in names:
        assert (early[j] == late[j]) == (max(days(S) for S in chains if j in S) == total)
    rush = {j: (rng.randint(0, min(2, tasks[j][0] - 1)), rng.randint(1, 9)) for j in names}
    deadline = total - rng.randint(0, 5)
    price = inf
    for cut in product(*(range(rush[j][0] + 1) for j in names)):          # 赶工：逐种压缩法枚举
        fast = {j: (tasks[j][0] - x, tasks[j][1]) for j, x in zip(names, cut)}
        if schedule.critical_path(fast)[0] <= deadline:
            price = min(price, sum(rush[j][1] * x for j, x in zip(names, cut)))
    got = schedule.crash(tasks, rush, deadline)
    assert (got is None) == (price == inf) and (got is None or isclose(got[0], price, abs_tol=1e-6))
    jobs = {j: (rng.randint(1, 9), rng.randint(1, 9)) for j in names}
    assert schedule.flow_shop(jobs, schedule.johnson(jobs))[0] == schedule.best_order(jobs, lambda o: schedule.flow_shop(jobs, o)[0])[0]
    p, w, due = ({j: rng.randint(1, 9) for j in 'abcde'} for _ in range(3))                  # 单机的三条规则
    due = {j: 3 * d for j, d in due.items()}
    done = lambda o: schedule.finish_times(p, o)
    for key, score in [(p.get, lambda o: sum(done(o).values())), (lambda j: p[j] / w[j], lambda o: sum(w[j] * t for j, t in done(o).items())),
                       (due.get, lambda o: max(t - due[j] for j, t in done(o).items()))]:
        assert score(sorted(p, key=key)) == schedule.best_order(p, score)[0]
    times, m = [rng.randint(1, 20) for _ in range(rng.randint(3, 9))], rng.randint(2, 3)
    got, plan, low = schedule.longest_first(times, m)
    best = schedule.best_split(times, m)
    assert low <= best <= got <= best * (4 / 3 - 1 / (3 * m)) + 1e-9 and sorted(sum(plan, [])) == sorted(times)


def check_dp(rng):
    layers = [('s',), *(tuple(f'{k}{i}' for i in range(rng.randint(2, 3))) for k in range(3)), ('t',)]
    g = {v: {} for L in layers for v in L}
    for a, b in zip(layers, layers[1:]):
        for u, v in product(a, b):
            g[u][v] = rng.randint(1, 9)
    assert dp.backward(g, layers)['s'][0] == shortest.dijkstra(g, 's')[0]['t']
    gains = [[0] + [rng.randint(0, 9) for _ in range(4)] for _ in range(3)]
    total = rng.randint(1, 8)
    value, plan = dp.allocate(gains, total)
    split = [x for x in product(range(5), repeat=3) if sum(x) <= total]
    assert value == max(sum(g[k] for g, k in zip(gains, x)) for x in split) == sum(g[k] for g, k in zip(gains, plan))
    need, setup, hold = [rng.randint(0, 90) for _ in range(6)], rng.randint(10, 200), rng.randint(1, 3)
    def bill(starts):                                                     # 指定哪几个月进货，直接记账
        last = [max(s for s in starts if s <= k) for k in range(6)]
        return setup * len(starts) + sum(hold * (k - last[k]) * need[k] for k in range(6))
    assert dp.lot_size(need, setup, hold)[0] == min(bill((0, *S)) for S in subsets(range(1, 6)))


def check_convex(rng):
    c, A = [rng.randint(1, 9) for _ in range(3)], [[rng.randint(1, 6) for _ in range(3)] for _ in range(2)]
    b, mu = [rng.randint(10, 30) for _ in range(2)], .001
    x, y = convex.barrier(c, A, b, [.1] * 3, 1)
    for m in (.1, .01, mu):
        x, y = convex.barrier(c, A, b, x, m)
    best = -linprog([-v for v in c], A_ub=A, b_ub=b).fun
    value, above = float(np.dot(c, x)), float(np.dot(b, y))
    assert value <= best + 1e-9 <= above + 2e-9 and isclose(above - value, 5 * mu, rel_tol=1e-3)               # 差恰好是墙数 × mu
    g = graph(rng)
    demands = {k: tuple(rng.sample('ABCDEF', 2)) for k in range(4)}
    total, slope = (lambda e, v: g[e[0]][e[1]] * (v + v * v / 4)), (lambda e, v: g[e[0]][e[1]] * (1 + v / 2))
    flow, rows = convex.frank_wolfe(g, demands, total, slope, 120)
    value, low = rows[-1]
    assert all(a[0] >= b[0] - 1e-9 and a[1] <= b[1] + 1e-9 for a, b in zip(rows, rows[1:])) and low <= value <= low * 1.02
    whole = {e: 0 for e in flow}                                          # 任何整条走的方案都不低于下界
    for s, t in demands.values():
        for e in edges_of(rng.choice(list(simple_paths(g, s, t)))):
            whole[e] += 1
    assert sum(total(e, v) for e, v in whole.items()) >= low - 1e-9


def check_uncertain(rng):
    p = [rng.randint(1, 5) for _ in range(3)]
    p = [x / sum(p) for x in p]
    need = sorted(rng.sample(range(10), 3))
    now, later = 3, rng.randint(4, 20)
    scenes = list(zip(p, need))
    cost = lambda x: now * x + later * sum(q * max(0, d - x) for q, d in scenes)
    x, rows = uncertain.buy_ahead(now, later, scenes)
    low = rows[-1][1]
    want = min(cost(d) for d in (0, *need))
    assert isclose(low, want, abs_tol=1e-6) and isclose(cost(x), want, abs_tol=1e-6)
    assert isclose(cost(stock.newsvendor(now, later - now, [(d, q) for q, d in scenes])[0]), want, abs_tol=1e-6)
    table = {k: [rng.randint(0, 30) for _ in p] for k in range(4)}
    best, mean, regret, info = uncertain.criteria(table, p)
    assert isclose(info, mean[best['平均最好']] - sum(q * min(t[s] for t in table.values()) for s, q in enumerate(p)), abs_tol=1e-9)
    assert info >= -1e-9 and regret[best['后悔最小']] == min(max(t[s] - min(u[s] for u in table.values()) for s in range(3)) for t in table.values())
    tree = ('碰', [(q, ('选', {k: t[s] for k, t in table.items()})) for s, q in enumerate(p)])                 # 先看情形，再选
    assert isclose(uncertain.rollback(tree), sum(q * max(t[s] for t in table.values()) for s, q in enumerate(p)))
    g = graph(rng)
    extra = {edge(u, v): rng.randint(0, 6) for u in g for v in g[u]}
    gamma = rng.randint(0, 3)
    worst = lambda q: length(g, q) + sum(sorted((extra[e] for e in edges_of(q)), reverse=True)[:gamma])
    got, path = uncertain.robust_path(g, extra, 'A', 'F', gamma)
    assert got == min(map(worst, simple_paths(g, 'A', 'F'))) == worst(path)
    price, k = {e: 1 + extra[e] for e in extra}, rng.randint(1, 4)
    todo = [(.5, {('A', 'E'): k}), (.5, {('A', 'F'): k})]                  # 两阶段：夹在事先知道与各备一套之间
    fare = undirected(price)
    alone = [k * min(20, shortest.dijkstra(fare, 'A')[0][t]) for t in 'EF']
    value = uncertain.reserve(g, price, todo, 20)[0]
    assert sum(alone) / 2 - 1e-6 <= value <= sum(alone) + 1e-6
    assert isclose(uncertain.reserve(g, price, [(1, todo[0][1])], 20)[0], alone[0], abs_tol=1e-6)


def check_stock(rng):
    """库存与排队的公式：对照定义式、逐项求和，以及升降相等的方程。"""
    demand, setup, hold = rng.randint(100, 5000), rng.randint(10, 200), rng.randint(1, 9)
    q, low = stock.eoq(demand, setup, hold)
    assert all(low <= stock.yearly_cost(q * k, demand, setup, hold) + 1e-9 for k in (.5, .9, 1.1, 2))
    mean, level = rng.randint(1, 40), rng.choice((.9, .95, .99))
    r, p = stock.reorder_point(mean, level)
    mass = [exp(-mean) * mean ** k / factorial(k) for k in range(r + 1)]
    assert isclose(sum(mass), p) and sum(mass) >= level > sum(mass[:-1])
    c, load = rng.randint(1, 8), rng.uniform(.2, .95)
    load *= c
    term = [load ** n / factorial(n) for n in range(c + 1)]
    assert isclose(queues.erlang_b(c, load), term[-1] / sum(term))
    tail = [term[-1] * (load / c) ** k for k in range(1, 3000)]            # 可以排队：把状态概率一项项加起来
    whole = sum(term) + sum(tail)
    assert isclose(queues.erlang_c(c, load), (term[-1] + sum(tail)) / whole, rel_tol=1e-6)
    assert isclose(queues.mean_wait(c, load) * load, sum(k * x for k, x in enumerate(tail, 1)) / whole, rel_tol=1e-6)   # Little 公式
    target = rng.choice((.1, .01))
    k = queues.servers_for(load, target)
    assert queues.erlang_b(k, load) <= target < queues.erlang_b(k - 1, load)
    arrive = sorted(rng.randint(0, 30) for _ in range(8))
    serve = [rng.randint(1, 5) for _ in arrive]
    seen = queues.waits(arrive, serve)
    assert all(s >= a and e == s + x for (s, e), a, x in zip(seen, arrive, serve)) and all(b[0] >= a[1] for a, b in zip(seen, seen[1:]))
    assert all(s == a or s == seen[i - 1][1] for i, ((s, _), a) in enumerate(zip(seen, arrive)))              # 不会无故空等


def check_mdp(rng):
    """值迭代对照线性规划，也对照逐条规则解方程。"""
    n = 3
    def chances():
        p = [rng.randint(1, 9) for _ in range(n)]
        return [x / sum(p) for x in p]
    P = [chances() for _ in range(n)]
    x = mdp.stationary(P)
    assert np.allclose(np.dot(x, P), x) and isclose(sum(x), 1)
    moves = {s: {a: [(p, rng.randint(0, 9), t) for t, p in enumerate(chances())] for a in 'ab'} for s in range(n)}
    V, policy, _ = mdp.value_iteration(moves, .9)
    exact = mdp.value_lp(moves, .9)
    assert all(isclose(V[s], exact[s], abs_tol=1e-6) for s in V)
    worth = []
    for rule in product('ab', repeat=n):                                  # 每条规则的价值：解一个方程组
        Q = np.array([[p for p, _, _ in moves[s][a]] for s, a in enumerate(rule)])
        gain = [sum(p * r for p, r, _ in moves[s][a]) for s, a in enumerate(rule)]
        worth.append(np.linalg.solve(np.eye(n) - .9 * Q, gain))
    assert np.allclose(np.max(worth, axis=0), [V[s] for s in range(n)], atol=1e-6)
    W, (hi, lo) = rng.randint(1, 4), sorted(rng.sample(range(1, 12), 2), reverse=True)
    leave = .4 / W
    M = mdp.admission(W, {'贵': (.3, hi), '便宜': (.3, lo)}, leave)
    assert all(isclose(sum(p for p, _, _ in outs), 1) for acts in M.values() for outs in acts.values())
    rule = mdp.value_iteration(M, .95)[1]
    cheap = ['便宜' in rule[k] for k in range(W)]
    assert all('贵' in rule[k] for k in range(W)) and cheap == sorted(cheap, reverse=True)                    # 预留规则：越满越挑


def check_games(rng):
    m, n = rng.randint(1, 4), rng.randint(1, 4)
    A = np.array([[rng.randint(-5, 9) for _ in range(n)] for _ in range(m)])
    v, x, y = games.matrix_game(A)
    assert isclose(max(x @ A), v, abs_tol=1e-6) and isclose(min(A @ y), v, abs_tol=1e-6)                       # 双方的保证碰头
    assert min(*x, *y) >= -1e-9 and isclose(sum(x), 1) and isclose(sum(y), 1)
    rows, *_ = games.fictitious_play(A.tolist(), 400)
    assert rows[-1][0] - 1e-9 <= v <= rows[-1][1] + 1e-9
    slow = {e: (rng.randint(0, 6), rng.randint(0, 3)) for e in network.ROADS}
    delay = {e: (lambda k, a=a, b=b: a + b * k) for e, (a, b) in slow.items()}
    users = rng.randint(1, 6)
    choice, times = games.equilibrium(network.ROUTES, delay, users)
    count = {e: sum(e in network.ROUTES[c] for c in choice) for e in delay}
    for c, t in zip(choice, times):                                       # 谁也不能单独换得更快
        assert t == sum(delay[e](count[e]) for e in network.ROUTES[c])
        for r in network.ROUTES:
            assert t <= sum(delay[e](count[e] + (e not in network.ROUTES[c])) for e in r) + 1e-9
    needs = {k: rng.randint(1, 12) for k in 'abcd'}
    share = games.shapley(needs, lambda S: max((needs[k] for k in S), default=0))
    marks = [0, *sorted(needs.values())]                                  # 分段平摊：每一段由用到它的人平分
    want = {k: sum(Fraction(b - a, 4 - i) for i, (a, b) in enumerate(zip(marks, marks[1:])) if needs[k] >= b) for k in needs}
    assert all(isclose(share[k], want[k]) for k in needs)
    for S in subsets(needs, 1):                                           # 任何几家单干都不划算
        assert sum(share[k] for k in S) <= max(needs[k] for k in S) + 1e-9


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
    """常见的错误写法：不许走回头路，支配时却只比代价和长度。“分层图路线”一章的练习用到它。"""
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
    direct, greedy, after = tables.flow_plans()                            # “再生器与端口”的小例子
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
    for hold, room in ((lambda r: r.expovariate(1), 0), (lambda r: 1, 0), (lambda r: r.expovariate(1), 10 ** 6)):
        lost, wait = queues.simulate(4, 3, hold, 60000, random.Random(5), room)              # 仿真对照公式
        assert abs(lost - (0 if room else queues.erlang_b(4, 3))) < .01 and abs(wait - (queues.mean_wait(4, 3) if room else 0)) < .05
    assert milp.rwa_ilp(L, network.DEMANDS, W)[:2] == (53, 0)
    assert isclose(colgen.column_generation(L, network.DEMANDS, W)[0], 53)


GROUPS = {'单纯形与变动范围': check_simplex, '覆盖、选址与割平面': check_modeling, '生成树与巡线': check_trees,
          '流、运输与指派': check_flows, '工期与排序': check_schedule, '动态规划': check_dp, '障碍法与 Frank–Wolfe': check_convex,
          '决策、两阶段与鲁棒': check_uncertain, '库存与排队公式': check_stock, '马尔可夫决策': check_mdp, '博弈': check_games,
          '最短路与 K 短路': check_shortest, '五种堆': check_heaps, '分离路径': check_disjoint, '多标签与多目标': check_labels,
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
