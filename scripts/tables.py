"""书中全部计算表格与曲线：每个函数返回表头和行，LaTeX 与终端共用同一份数据。

@table(名字, 列格式, 表头)      -> book/generated/tab-名字.tex
@plot(名字, 列名)               -> book/generated/plot-名字.dat
"""
from __future__ import annotations
import copy
import csv
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, permutations
import json
from math import comb, factorial, inf
from pathlib import Path
from orbook import (bhk, colgen, convex, cuts, disjoint, dp, flows, games, groom, layered, ksp, labels, lagrangian, mdp,
                    modeling, multiobj, network, queues, regen, rwa, schedule, shortest, simplex, stock, tours, trees, uncertain)
from orbook.graph import arcs, edge, edges_of, length, simple_paths, undirected
from orbook.network import C, COST, DEMANDS, L, LENGTH, NODES, NSF, W, straight

BOOK = Path(__file__).resolve().parents[1] / 'book'
EXP = json.loads((BOOK / 'data/experiments.json').read_text())
SOLVER = json.loads((BOOK / 'data/port-solver.json').read_text())
BENCH = list(csv.DictReader((BOOK / 'data/heap-bench.csv').open()))
TABLES, PLOTS = {}, {}


def table(name, spec, header):
    def wrap(f):
        TABLES[name] = (spec, header, f)
        return f
    return wrap


def plot(name, header):
    def wrap(f):
        PLOTS[name] = (header, f)
        return f
    return wrap


def p(path):
    return '–'.join(map(str, path)) if path else '—'


def e_(e):
    return '–'.join(map(str, e))


def f(x, k=2):
    """去掉多余的零：3.0 -> 3，0.667 -> 0.667。"""
    if x == inf:
        return r'$\infty$'
    s = f'{x:.{k}f}'
    return s.rstrip('0').rstrip('.') if '.' in s else s


def m(x, k=2):
    return f'${f(x, k)}$' if x != inf else f(x)


# ---------------- 建模：变量、界与证明 ----------------
def routes_af():
    return sorted((length(L, q), length(C, q), q) for q in simple_paths(L, 'A', 'F'))


@table('routes', 'lcccc', ['路', '边数', '长度（百公里）', '费用（万元）', '是否最短'])
def t_routes():
    rows = routes_af()
    return [[p(q), len(q) - 1, l, c, r'\textbf{是}' if i == 0 else ''] for i, (l, c, q) in enumerate(rows)]


@table('demands', 'lcccccc', ['业务', *DEMANDS])
def t_demands():
    first = {d: shortest.shortest(L, s, t) for d, (s, t) in DEMANDS.items()}
    return [['端点', *[f'{s}–{t}' for s, t in DEMANDS.values()]],
            ['最短路', *[p(first[d][1]) for d in DEMANDS]],
            ['长度', *[first[d][0] for d in DEMANDS]]]


TOLLS = {('A', 'B'): 4, ('C', 'E'): 2}          # 序章的过路费


@table('tolls', 'lcccccc', ['业务', *DEMANDS])
def t_tolls():
    toll = lambda q: sum(TOLLS.get(e, 0) for e in edges_of(q))
    best = {d: min((length(L, q) + toll(q), length(L, q), q) for q in simple_paths(L, s, t))    # 并列取较短的
            for d, (s, t) in DEMANDS.items()}
    return [['综合价最小的路', *[p(q) for _, _, q in best.values()]],
            ['长度', *[l for _, l, _ in best.values()]],
            ['过路费', *[total - l for total, l, _ in best.values()]],
            None, ['综合价', *[total for total, _, _ in best.values()]]]


def three_plans():
    R1, R2 = (rwa.candidate_routes(L, DEMANDS, k) for k in (1, 2))
    a, _ = rwa.ksp_first_fit(L, R1, W, list(DEMANDS))
    b, _ = rwa.ksp_first_fit(L, R2, W, list(DEMANDS))
    from orbook.milp import rwa_ilp
    c = rwa_ilp(L, DEMANDS, W)[2]
    return a, b, c


@table('three-plans', 'lccc', ['业务', '甲：只走最短路', '乙：不行就换第二短', '丙：最优方案'])
def t_three():
    plans = three_plans()
    cell = lambda pl, d: f'{p(pl[d][0])}，$\\lambda_{pl[d][1] + 1}$' if d in pl else r'\textbf{拒绝}'
    rows = [[f'{d}（{s}–{t}）', *[cell(pl, d) for pl in plans]] for d, (s, t) in DEMANDS.items()]
    s = [rwa.summary(L, DEMANDS, pl) for pl in plans]
    return rows + [None, ['拒绝条数', *[x[0] for x in s]], ['总长度', *[x[1] for x in s]]]


def frac(x):
    """分数印成 $-\\tfrac{3}{4}$，整数照印。"""
    x = Fraction(x)
    sign, a, b = '-' if x < 0 else '', abs(x.numerator), x.denominator
    return f'${sign}{a}$' if b == 1 else f'${sign}\\tfrac{{{a}}}{{{b}}}$'


def board_final():
    """板卡问题走到最优的字典。"""
    goal, rows = simplex.dictionary(*network.BOARD)
    simplex.simplex(goal, rows)
    return goal, rows


SUB = {'x1': '$x_1$', 'x2': '$x_2$', 's1': '$s_1$', 's2': '$s_2$'}


@table('bases', 'ccccc', ['令哪两个为 0', '解出', '点 $(x_1,x_2)$', '利润', '可行吗'])
def t_bases():
    c, A, b = network.BOARD
    names, out = ['x1', 'x2', 's1', 's2'], []
    for zero in combinations(names, 2):
        goal, rows = simplex.dictionary(c, A, b)
        for v in zero:                       # 逐个换位，直到 zero 里的两个都在基外
            if v in rows:
                enter = next(u for u in rows[v] if u != 1 and u not in zero and rows[v][u])
                simplex.pivot(goal, rows, enter, v)
        value = {v: rows[v][1] if v in rows else Fraction(0) for v in names}
        bad = [v for v in names if value[v] < 0]
        rest = '，'.join(f'{SUB[v]} $= {f(float(value[v]))}$' for v in names if v not in zero)
        out.append([f'{SUB[zero[0]]}, {SUB[zero[1]]}', rest, f"$({f(float(value['x1']))},{f(float(value['x2']))})$",
                    '—' if bad else f(float(goal[1])), f'{SUB[bad[0]]} 是负数' if bad else r'\textbf{是}'])
    return out


@table('simplex', 'ccccccc', ['步骤', '', '常数', '$x_1$', '$x_2$', '$s_1$', '$s_2$'])
def t_simplex():
    goal, rows = simplex.dictionary(*network.BOARD)
    out = []

    def snap(name):
        for i, (v, r) in enumerate([('利润', goal), *sorted(rows.items())]):
            out.append([name if i == 0 else '', SUB.get(v, v), frac(r[1]), *[frac(r[u]) if u in r else '' for u in SUB]])

    snap('起点')
    while any(k > 0 for v, k in goal.items() if v != 1):
        enter = max((v for v in goal if v != 1), key=goal.get)
        leave = min((v for v in rows if rows[v][enter] < 0), key=lambda v: -rows[v][1] / rows[v][enter])
        simplex.pivot(goal, rows, enter, leave)
        out.append(None)
        snap(f'{SUB[enter]} 进，{SUB[leave]} 出')
    return out


@table('simplex-steps', 'rrrr', ['变量数＝约束数', '平均步数', '最多步数', '候选的基'])
def t_simplex_steps():
    big = lambda x: f'{x:,}' if x < 10 ** 7 else f'${x / 10 ** (len(str(x)) - 1):.1f}\\times10^{{{len(str(x)) - 1}}}$'
    return [[n, f(a, 1), b, big(comb(2 * n, n))] for n, a, b in EXP['simplex_steps']['random']]


@table('sensitivity', 'lcccc', ['', '取值', '价格', '数据现在是', '在此范围内结论不变'])
def t_sensitivity():
    goal, rows = board_final()
    c, _, b = network.BOARD
    span = lambda now, r: f'${f(float(now + r[0]))}$ 到 ${f(float(now + r[1]))}$'
    out = [[f'{n}板卡的利润', f(float(rows[x][1])) + ' 块', '—', v, span(v, simplex.profit_range(goal, rows, x))]
           for n, x, v in zip('甲乙', ('x1', 'x2'), c)]
    out.append(None)
    return out + [[n, '用完', f(float(-goal[s])), v, span(v, simplex.resource_range(rows, s))]
                  for n, s, v in zip(('电力', '槽位'), ('s1', 's2'), b)]


@table('link-slack', 'lcccccccc', ['光纤', *[e_(e) for e in LENGTH]])
def t_link_slack():
    """A 到 F：在用的光纤最多能变长多少，没用的至少要变短多少，最短路才会改变。"""
    best, now = shortest.shortest(L, 'A', 'F')
    used = edges_of(now)
    a, b = shortest.dijkstra(L, 'A')[0], shortest.dijkstra(L, 'F')[0]
    without = lambda e: shortest.shortest(disjoint.without_edges(L, [e]), 'A', 'F')[0]
    via = lambda u, v: min(a[u] + b[v], a[v] + b[u]) + L[u][v]
    return [['现在的长度', *LENGTH.values()], ['在最短路上吗', *['是' if e in used else '' for e in LENGTH]],
            ['改变多少才会换路', *[f'$+{without(e) - best}$' if e in used else f'$-{via(*e) - best}$' for e in LENGTH]]]


@table('link-prices', 'lrrrrr', ['链路', '价格', '加 1 个', '加 2 个', '加 4 个', '加 8 个'])
def t_link_prices():
    return [[e_(r['link']), f(r['price']), *[f(v) for v in r['saved']]] for r in EXP['link_prices']]


def site_reach():
    D = bhk.closure(L)[0]
    return {u: {v for v in NODES if D[u][v] <= network.SITE_REACH} for u in NODES}


@table('cover', 'lcccccc', ['在哪设站', *NODES])
def t_cover():
    reach, fee = site_reach(), network.SITE_FEE
    return [['开办费', *fee.values()], ['8 以内的城市', *[''.join(sorted(reach[u])) for u in NODES]],
            ['平均每座城市', *[f(fee[u] / len(reach[u])) for u in NODES]]]


@table('facility', 'lccc', ['写法', '线性松弛', '整数最优', '间隙'])
def t_facility():
    D = bhk.closure(L)[0]
    best = modeling.facility(D, 10)[0]
    low = [modeling.facility(D, 10, tight, True)[0] for tight in (False, True)]
    names = [r'合写：$\sum_jx_{ij}\le6y_i$', r'分写：$x_{ij}\le y_i$']
    return [[n, f(v), f(best), f'{100 * (1 - v / best):.0f}\\%'] for n, v in zip(names, low)]


@table('cover-nets', 'crrrr', ['网络', '贪心', '最优', '线性松弛', '最大的一站管几座'])
def t_cover_nets():
    return [[r['seed'], r['greedy'], f(r['best']), f(r['relaxed']), r['largest']] for r in EXP['cover_nets']]


def gomory_rounds():
    """逐轮记录当前解、上限，以及换算成 x1、x2 的割。"""
    _, A, b = network.BOARD
    known = {f's{i}': [Fraction(r), *map(Fraction, a)] for i, (a, r) in enumerate(zip(A, b), 1)}      # 右端、系数
    goal, rows = board_final()
    all_cuts = simplex.gomory(*map(copy.deepcopy, (goal, rows)))
    out = []
    for k, (_, _, cut) in enumerate(all_cuts, 1):
        now = simplex.point(rows, ['x1', 'x2'])
        line = [cut[1], Fraction(0), Fraction(0)]
        for v, a in cut.items():
            if v != 1:
                line = [x + a * y for x, y in zip(line, known[v])]
        known[f'g{k}'] = line
        out.append((now, goal[1], line))
        rows[f'g{k}'] = dict(cut)
        simplex.dual_simplex(goal, rows)
    return out + [(simplex.point(rows, ['x1', 'x2']), goal[1], None)]


@table('gomory', 'cccc', ['轮次', '线性规划的解', '上限', '由此得到的割'])
def t_gomory():
    pt = lambda x: '(' + ', '.join(f(float(v)) for v in x) + ')'
    return [[k, pt(x), f(float(v)), '已是整数，停' if c is None else f'${c[1]}x_1+{c[2]}x_2\\le{c[0]}$']
            for k, (x, v, c) in enumerate(gomory_rounds(), 1)]


@table('cover-cuts', 'cclc', ['轮次', '上限', '线性规划的解（a、b、c、d 各装多少）', '不能同时全装的组合'])
def t_cover_cuts():
    width, gain = zip(*network.CALLS.values())
    names = list(network.CALLS)
    return [[k, f(v), '，'.join(f(x) if x > 1e-9 else '0' for x in xs), '、'.join(names[i] for i in c) if c else '没有违反的，停']
            for k, (v, xs, c) in enumerate(cuts.cover_cuts(width, gain, network.SLOTS), 1)]


@table('tour-cuts', 'ccl', ['轮次', '线性规划的值', '走成几个圈'])
def t_tour_cuts():
    small = lambda S: S if len(S) <= 7 else sorted(set(network.NSF) - set(S))      # 割的两边等价，列点少的一边
    return [[k, f(v), '；'.join('、'.join(map(str, small(S))) + ' 自成一圈' for S in c) or '只有一个圈，停']
            for k, (v, c) in enumerate(EXP['tour_cuts']['nsf']['rows'], 1)]


# ---------------- 最短路 ----------------
@table('dijkstra', 'ccccccc', ['轮次', '定下的点', *[f'$d(\\mathrm{{{v}}})$' for v in 'BCDEF']])
def t_dijkstra():
    out, done = [], []
    for i, (u, _, dist, prev, changed) in enumerate(shortest.dijkstra_trace(L, 'A'), 1):
        done.append(u)
        cells = []
        for v in 'BCDEF':
            s = m(dist.get(v, inf))
            cells.append(r'\textbf{定}' if v in done and v != u else (f'\\textbf{{{s}}}$\\leftarrow${prev[v]}' if v in changed else s))
        out.append([i, u, *cells])
    return out


@table('lazy-heap', 'cclll', ['轮次', '弹出', '处理', '新压入', '堆中剩余（键最小的在前）'])
def t_lazy():
    dist, done, heap, out, i = {'A': 0}, set(), [(0, 'A')], [], 0
    while heap:
        i += 1
        d, u = heappop(heap)
        if u in done:
            out.append([i, f'({d}, {u})', '旧记录，跳过', '—', '，'.join(f'({a}, {b})' for a, b in sorted(heap)) or '空'])
            continue
        done.add(u)
        new = []
        for v, w in L[u].items():
            if v not in done and d + w < dist.get(v, inf):
                dist[v] = d + w
                heappush(heap, (d + w, v))
                new.append(f'({d + w}, {v})')
        out.append([i, f'({d}, {u})', f'定下 {u}', '，'.join(new) or '—', '，'.join(f'({a}, {b})' for a, b in sorted(heap)) or '空'])
    return out


@table('heap-ops', 'lrrrr', ['队列', '入队', '减键', '比较次数', '元素移动次数'])
def t_heap_ops():
    out = []
    for name in ('二叉堆', '四叉堆', '八叉堆', '配对堆'):
        r = EXP['heap_counts'][name]
        out.append([name, f"{r['ops'][0]:,}", f"{r['ops'][1]:,}", f"{r['compares']:,}", f"{r['moves']:,}"])
    return out


QUEUE = {'bucket': '桶队列', 'binary': '二叉堆', '4-ary': '四叉堆', '8-ary': '八叉堆',
         'lazy': '惰性二叉堆', 'pairing': '配对堆', 'fibonacci': '斐波那契堆'}


def bench(graph):
    return {r['queue']: float(r['ms']) for r in BENCH if r['graph'] == graph}


@table('heap-time', 'lrrr', ['队列', '网格图', '随机稀疏图', '稠密图'])
def t_heap_time():
    g = [bench(x) for x in ('grid', 'sparse', 'dense')]
    best = [min(x.values()) for x in g]
    cell = lambda v, b: f'\\textbf{{{v:.1f}}}' if v == b else f'{v:.1f}'
    return [[QUEUE[q], *[cell(x[q], b) for x, b in zip(g, best)]] for q in QUEUE]


@table('astar', 'ccccc', ['轮次', '弹出', r'$g$（已走）', r'$h$（直线到 F）', r'$f=g+h$'])
def t_astar():
    dist, _, order = shortest.astar(L, 'A', 'F', straight)
    return [[i, v, dist[v], f'{straight(v):.2f}', f'{dist[v] + straight(v):.2f}'] for i, v in enumerate(order, 1)]


@table('astar-grid', 'lrrrrr', ['边权范围', '最短距离', 'Dijkstra 出堆', 'A* 出堆', '1.5 倍加权出堆', '加权所得长度'])
def t_astar_grid():
    return [[k, f"{r['best']:,}", f"{r['dijkstra']:,}", f"{r['astar']:,}", f"{r['weighted']:,}", f"{r['weighted_len']:,}"]
            for k, r in EXP['astar'].items()]


@table('yen', 'cclccl', ['求第几条', '岔开处', '禁用的下一跳', '得到的路', '长度', '去向'])
def t_yen():
    found, rows = ksp.yen_trace(L, 'A', 'F', 4)
    out, last = [], None
    for k, root, banned, path, fresh in rows:
        if last and k != last:
            out.append(None)
        last = k
        out.append([k, p(root), '、'.join(banned), p(path), length(L, path) if path else '—',
                    '进入候选堆' if fresh else ('重复，丢弃' if path else '走不通')])
    return out


@table('ksp-stats', 'crr', ['$K$', '与最短路共用链路的比例', '第 $K$ 条与第一条的长度比'])
def t_ksp_stats():
    return [[k, f"{100 * r['share']:.0f}\\%", f"{r['stretch']:.2f}"] for k, r in EXP['ksp']['rows'].items()]


# ---------------- 网络与阶段 ----------------
@table('mst', 'cccll', ['次序', '光缆', '长度', '选吗', '看过之后的分组'])
def t_mst():
    group, out = {v: v for v in NODES}, []
    for i, ((u, v), w, ok) in enumerate(trees.kruskal(NODES, LENGTH)[1], 1):
        if ok:
            a, b = sorted((group[u], group[v]))
            group = {x: a if g == b else g for x, g in group.items()}
        teams = '｜'.join(''.join(x for x in NODES if group[x] == g) for g in sorted(set(group.values())))
        out.append([i, e_((u, v)), w, r'\textbf{选}' if ok else '两端已连通，不选', teams])
    return out


@table('prim', 'lccccc', ['', *'BCDEF'])
def t_prim():
    key = {v: L[u][v] for u, v in trees.prim(L, 'A')[1]}
    dist = shortest.dijkstra(L, 'A')[0]
    return [['Prim：接上它的那根光缆', *[key[v] for v in 'BCDEF']], ['Dijkstra：从 A 走到它的总长', *[dist[v] for v in 'BCDEF']]]


@table('tree-tour', 'lrrrr', ['实例', '最小生成树', '沿树绕行', '最优巡回', '绕行比最优多'])
def t_tree_tour():
    D = bhk.closure(L)[0]
    tree, tour = trees.tree_tour(D, 'A')
    rows = [('六城网', tree, tours.tour_length(D, tour), round(cuts.subtour_bound(D)[0]))]
    rows += [(n, EXP['tour_cuts'][k]['tree'], EXP['tour_cuts'][k]['walk'], round(EXP['tour_cuts'][k]['value']))
             for n, k in (('NSFNET', 'nsf'), ('60 个随机点', 'sixty'))]
    return [[n, a, b, c, f'{100 * (b / c - 1):.0f}\\%'] for n, a, b, c in rows]


def spare():
    return flows.max_flow(undirected(network.SPARE), 'A', 'F')


@table('maxflow', 'clcl', ['次序', '这次走的路', '开几条', '说明'])
def t_maxflow():
    cap, room, out = undirected(network.SPARE), {u: dict(n) for u, n in undirected(network.SPARE).items()}, []
    for i, (path, k) in enumerate(spare()[1], 1):
        back = [e_((u, v)) for u, v in arcs(path) if room[u][v] > cap[u][v]]
        for u, v in arcs(path):
            room[u][v] -= k
            room[v][u] += k
        full = [e_((u, v)) for u, v in arcs(path) if room[u][v] == 0]
        out.append([i, p(path), k, (f"沿 {'、'.join(back)} 退回 {k} 条；" if back else '') + f"{'、'.join(full)} 用满"])
    return out


@table('fiber-cuts', 'lrrr', ['不共用光纤的路最多几条', '2', '3', '4'])
def t_fiber_cuts():
    return [['城市对的个数', *[EXP['fiber_cuts'][k] for k in '234']]]


def depot():
    """备用板卡的调运：运费表，以及最小元素法、最优两套方案。"""
    D = bhk.closure(L)[0]
    return D, flows.cheapest_cell(D, network.STOCK, network.SHORT), flows.transport(D, network.STOCK, network.SHORT)


@table('transport', 'lcccc', ['从＼到', 'B', 'D', 'E', '存量'])
def t_transport():
    D = depot()[0]
    return [[u, *[D[u][v] for v in network.SHORT], n] for u, n in network.STOCK.items()] + [None, ['缺口', *network.SHORT.values(), '']]


@table('transport-plans', 'llr', ['做法', '从哪送到哪（块数）', '运费'])
def t_transport_plans():
    D, (a, one), (b, two, _) = depot()
    show = lambda plan: '，'.join(f'{i}→{j}（{x}）' for (i, j), x in plan.items())
    assert all(v == sum(D[i][j] * x for (i, j), x in plan.items()) for v, plan in ((a, one), (b, two)))
    return [['总是先用最便宜的一条线', show(one), a], ['最优', show(two), b]]


@table('ssp', 'clcc', ['次序', '沿哪条路送', '送几块', '每块多花'])
def t_ssp():
    show = lambda path: '→'.join(v[1] for v in path[1:-1])
    return [[i, show(path), k, w] for i, (path, k, w) in enumerate(depot()[2][2], 1)]


@table('assign-scale', 'rrrr', ['人数', '逐个挑最便宜的', '最优', '贪心多花'])
def t_assign_scale():
    return [[n, f(a, 1), f(b, 1), f'{100 * (a / b - 1):.0f}\\%'] for n, a, b in EXP['assign_scale']]


@table('tasks', 'clrcrrr', ['工序', '内容', '天数', '紧前工序', '最早开始', '最晚开始', '机动时间'])
def t_tasks():
    _, early, late = schedule.critical_path(network.TASKS)
    mark = lambda j: f'\\textbf{{{j}}}' if early[j] == late[j] else j
    return [[mark(j), network.TASK_NAME[j], d, '、'.join(before) or '—', early[j], late[j], late[j] - early[j]]
            for j, (d, before) in network.TASKS.items()]


@table('crash', 'crrl', ['工期', '赶工费', '比上一行多', '压缩哪几道（天数）'])
def t_crash():
    out, last = [], 0
    for T in range(schedule.critical_path(network.TASKS)[0], 7, -1):
        cost, cut = schedule.crash(network.TASKS, network.RUSH, T)
        out.append([T, f(cost), f(cost - last) if out else '—', '、'.join(f'{j}（{f(x)}）' for j, x in cut.items() if x > 1e-6) or '—'])
        last = cost
    return out


@table('pert', 'lrrr', ['答应几天完工', '12', '13', '14'])
def t_pert():
    path = [j for j in 'acfg']
    mean, var = map(sum, zip(*[schedule.three_point(*network.GUESS[j]) for j in path]))
    pct = lambda x: f'{100 * x:.0f}\\%'
    return [['只看关键路径，按正态分布估算', *[pct(schedule.normal_cdf((d - mean) / var ** .5)) for d in (12, 13, 14)]],
            ['抽两万次样，每次重算工期', *[pct(r[2]) for r in EXP['plan_simulation']]]]


@table('rules', 'lcrrr', ['规则', '次序', '完成时刻之和', '乘上权重再求和', '最多迟几小时'])
def t_rules():
    size, due, weight = ({j: r[k] for j, r in network.JOBS.items()} for k in range(3))
    rules = {'按到达次序': lambda j: 0, '用时短的先做': size.get, '用时除以权重，小的先做': lambda j: size[j] / weight[j], '期限早的先做': due.get}
    rows = []
    for name, key in rules.items():
        order = sorted(network.JOBS, key=key)
        end = schedule.finish_times(size, order)
        rows.append([name, ''.join(order), sum(end.values()), sum(weight[j] * t for j, t in end.items()), max(0, *(end[j] - due[j] for j in order))])
    best = [min(r[k] for r in rows) for k in (2, 3, 4)]
    return [r[:2] + [f'\\textbf{{{v}}}' if v == b else v for v, b in zip(r[2:], best)] for r in rows]


@table('team-gaps', 'lrrrr', ['任务数', *[str(r[0]) for r in EXP['team_gaps']]])
def t_team_gaps():
    pct = lambda x: f'{100 * x:.1f}\\%'
    return [['平均比下界多', *[pct(r[1]) for r in EXP['team_gaps']]], ['最多比下界多', *[pct(r[2]) for r in EXP['team_gaps']]]]


@table('knapsack', 'l' + 'c' * 11, ['可用格数', *range(11)])
def t_knapsack():
    width, gain = zip(*network.CALLS.values())
    grid = dp.knapsack(width, gain, network.SLOTS)[2]
    names = ['一条也不看', *[f'看到 {"、".join(list(network.CALLS)[:i])}' for i in range(1, 5)]]
    return [[n, *row] for n, row in zip(names, grid)]


GAINS = {'甲': [0, 3, 7, 8, 9], '乙': [0, 1, 2, 11, 12], '丙': [0, 4, 5, 6, 7]}       # 各分到 0 到 4 个波长的收益


@table('gains', 'lccccc', ['分到几个波长', *map(str, range(5))])
def t_gains():
    return [[f'{k}光纤的收益', *g] for k, g in GAINS.items()]


# ---------------- 带约束的路由 ----------------
def residual_graph():
    p1 = shortest.shortest(L, 'A', 'F')[1]
    r = {u: dict(n) for u, n in L.items()}
    for u, v in arcs(p1):
        del r[u][v]
        r[v][u] = -L[u][v]
    return r


@table('residual-bf', 'cccccc', ['扫描轮次', *[f'$d(\\mathrm{{{v}}})$' for v in 'BCDEF']])
def t_residual():
    r = residual_graph()
    dist, prev, out = {'A': 0}, {}, []
    out.append([0, *[m(dist.get(v, inf)) for v in 'BCDEF']])
    for k in range(1, 7):
        new, np = dict(dist), dict(prev)
        for u in dist:                       # 同步更新：每轮只用上一轮的值
            for v, w in r[u].items():
                if dist[u] + w < new.get(v, inf):
                    new[v], np[v] = dist[u] + w, u
        if new == dist:
            break
        out.append([k, *[(f'\\textbf{{{m(new[v])}}}$\\leftarrow${np[v]}' if new.get(v) != dist.get(v) else m(new.get(v, inf))) for v in 'BCDEF']])
        dist, prev = new, np
    return out


@table('reduced', 'lcccccccc', ['无向边', *[e_(e) for e in LENGTH]])
def t_reduced():
    d = shortest.dijkstra(L, 'A')[0]
    return [['原长度', *LENGTH.values()],
            ['去程（字母序向前）', *[w + d[u] - d[v] for (u, v), w in LENGTH.items()]],
            ['回程', *[w + d[v] - d[u] for (u, v), w in LENGTH.items()]]]


def label_trace(limit=13):
    """与 labels.pareto_labels 同样的规则，逐步记录。"""
    heap, kept, out, i = [(0, 0, ('A',))], {v: [] for v in L}, [], 0
    while heap:
        c, l, path = heappop(heap)
        i += 1
        v = path[-1]
        if any(labels.dominates(o, (c, l)) for o in kept[v]):
            out.append([i, p(path), f'({c}, {l})', '被支配，丢弃', '—'])
            continue
        kept[v].append((c, l))
        if v == 'F':
            out.append([i, p(path), f'({c}, {l})', '到达终点，停', '—'])
            break
        new, cut = [], []
        for w in C[v]:
            if w in path:
                continue
            c2, l2 = c + C[v][w], l + L[v][w]
            if l2 > limit:
                cut.append(f'{w}({c2}, {l2})')
            elif not any(labels.dominates(o, (c2, l2)) for o in kept[w]):
                new.append(f'{w}({c2}, {l2})')
                heappush(heap, (c2, l2, path + (w,)))
        out.append([i, p(path), f'({c}, {l})', '，'.join(new) or '—', '，'.join(cut) or '—'])
    return out


@table('labels', 'clcll', ['次序', '弹出的路', '(费用, 长度)', '扩展出的标签', '超过 13，剪掉'])
def t_labels():
    return label_trace()


@table('closure', 'ccccccc', ['', *NODES])
def t_closure():
    D, _ = bhk.closure(L)
    return [[f'\\textbf{{{u}}}', *[D[u][v] for v in NODES]] for u in NODES]


@table('bhk-growth', 'rrrr', ['必经点数 $k$', '全部次序 $k!$', '状态数 $k2^{k-1}$', '计算量量级 $k^22^k$'])
def t_growth():
    big = lambda x: f'{x:,}' if x < 10 ** 10 else f'${x / 10 ** (len(str(x)) - 1):.1f}\\times10^{{{len(str(x)) - 1}}}$'
    return [[k, big(factorial(k)), big(k * 2 ** (k - 1)), big(k * k * 2 ** k)] for k in (3, 5, 10, 15, 20)]


@table('bhk', 'cccc', ['已访问集合 $S$', '最后一点 $v$', '最短长度 $f(S,v)$', '上一点'])
def t_bhk():
    D, _ = bhk.closure(L)
    _, _, t = bhk.bhk(D, 'A', 'F', ('B', 'C', 'E'))
    out, size = [], 1
    for (S, v), (d, u) in t.items():
        if len(S) != size:
            out.append(None)
            size = len(S)
        out.append(['\\{' + ', '.join(sorted(S)) + '\\}', v, d, u])
    return out


@table('orders', 'lccc', ['次序', '各段长度', '总长', ''])
def t_orders():
    D, _ = bhk.closure(L)
    rows = []
    for q in permutations('BCE'):
        o = ('A', *q, 'F')
        seg = [D[a][b] for a, b in arcs(o)]
        rows.append((sum(seg), o, seg))
    best = min(rows)[0]
    nn = bhk.nearest_neighbor(D, 'A', 'F', ('B', 'C', 'E'))[1]
    return [[p(o), '+'.join(map(str, seg)), t, '最优' if t == best else ('就近策略' if o == nn else '')] for t, o, seg in rows]


@table('payments', 'lcccccc', ['路', '费用 $c$', r'长度 $\ell$', *[f'$\\lambda={x}$' for x in ('0', '1', '1.5', '3')]])
def t_payments():
    front = multiobj.pareto([(length(C, q), length(L, q), q) for q in simple_paths(L, 'A', 'F')])
    pay = lambda c, l, lam: c + lam * (l - 13)
    rows = [[p(q), c, l, *[m(pay(c, l, x)) for x in (0, 1, 1.5, 3)]] for c, l, q in front]
    low = [min(pay(length(C, q), length(L, q), x) for q in simple_paths(L, 'A', 'F')) for x in (0, 1, 1.5, 3)]
    return rows + [None, [r'最小值 $L(\lambda)$', '', '', *[f'\\textbf{{{m(v)}}}' for v in low]]]


@table('larac', 'ccccccc', ['轮次', '便宜端', '短端', r'$\lambda$', '综合价最小的路', r'界 $L(\lambda)$', '下一步'])
def t_larac():
    _, _, _, rows = lagrangian.larac(C, L, 'A', 'F', 13)
    pt = lambda q: f'{p(q)}（{length(C, q)}, {length(L, q)}）'
    out = []
    for i, (lam, a, b, q, v) in enumerate(rows, 1):
        end = i == len(rows)
        out.append([i, pt(a), pt(b), m(lam), '两端并列' if end else p(q), m(v), '停止' if end else '替换便宜端'])
    return out


def dual_rows(n=6):
    return lagrangian.capacity_dual(L, DEMANDS, W, lambda k: 1 / k, n)[1]


@table('dual', 'cclll', ['轮次 $k$', r'界 $L(\boldsymbol\lambda)$', '本轮价格（其余为 0）', '超过 2 的负载', '价格变动'])
def t_dual():
    rows, out = dual_rows(), []
    for i, (k, v, _, lam, load, _) in enumerate(rows[:5]):
        nxt = rows[i + 1][3]
        price = '，'.join(f'{e_(e)}: {f(x, 3)}' for e, x in lam.items() if x) or '全为 0'
        over = '，'.join(f'{e_(e)}: {x}' for e, x in load.items() if x > W)
        delta = '，'.join(f'{e_(e)} ${nxt[e] - lam[e]:+.3f}$' for e in lam if abs(nxt[e] - lam[e]) > 1e-9)
        out.append([k, f(v, 3), price, over, delta])
    return out


STEPS = {'const': lambda k: 1.0, 'small': lambda k: 0.3, 'harmonic': lambda k: 1 / k, 'sqrt': lambda k: 2 / k ** .5}


@plot('dual', ['k', *STEPS])
def p_dual():
    runs = [lagrangian.capacity_dual(L, DEMANDS, W, s, 40)[1] for s in STEPS.values()]
    return [[k + 1, *[r[k][1] for r in runs]] for k in range(40)]


@table('dual-steps', 'lrrrrr', ['步长规则', '第 1 轮', '第 5 轮', '第 10 轮', '第 20 轮', '第 100 轮'])
def t_dual_steps():
    names = {'const': '固定 $1$', 'small': '固定 $0.3$', 'harmonic': '递减 $1/k$', 'sqrt': r'递减 $2/\sqrt k$'}
    out = []
    for key, s in STEPS.items():
        r = lagrangian.capacity_dual(L, DEMANDS, W, s, 100)[1]
        out.append([names[key], *[f'{r[i - 1][2]:.2f}' for i in (1, 5, 10, 20, 100)]])
    return out


# ---------------- 启发式 ----------------
def closure6():
    return bhk.closure(L)[0]


@table('swap', 'cllc', ['轮次', '当前巡回（长度）', '四个相邻交换的结果', '选择'])
def t_swap():
    D, t, out = closure6(), tuple('ABEDCF'), []
    _, _, hist = tours.descend(D, t, tours.swap_moves)
    for i, (now, tour, value, name) in enumerate(hist, 1):
        opts = [f'{tour[k[1]]}{tour[k[1] + 1]}: {tours.tour_length(D, x)}' for k, x in tours.swap_moves(tour)]
        pick = '没有改进，停' if value >= now else f'换 {tour[name[1]]}{tour[name[1] + 1]}'
        out.append([i, f'{p(tour)}（{now}）', '，'.join(opts), pick])
    return out


@table('tabu', 'cllll', ['轮次', '当前巡回（长度）', '候选交换与结果', '禁忌中', '选择'])
def t_tabu():
    D = closure6()
    _, _, hist = tours.tabu_search(D, tuple('ABEFDC'), 3, 2)
    tour, out = tuple('ABEFDC'), []
    for k, now, options, pair, value in hist:
        opts = '，'.join(f'{a}{b}: {v}' for v, (a, b), _, _ in options)
        ban = '，'.join(f'{a}{b}' for _, (a, b), _, x in options if x) or '无'
        out.append([k, f'{p(tour)}（{now}）', opts, ban, f'换 {pair[0]}{pair[1]}'])
        tour = next(t for v, q, t, _ in options if q == pair)
    out.append(['', f'{p(tour)}（{value}）', '', '', '刷新纪录'])
    return out


@plot('tabu', ['k', 'length'])
def p_tabu():
    return [[k, v] for k, v in enumerate(EXP['tour_60']['tabu_trace'])]


@table('tour-nsf', 'lrrr', ['方法', '长度', '改进步数', '比最优多'])
def t_tour_nsf():
    r = EXP['tour_nsf']
    gap = lambda v: f'{100 * (v / r["opt"] - 1):.1f}\\%'
    return [['就近构造', r['nn'], '—', gap(r['nn'])], ['相邻交换', *r['swap'], gap(r['swap'][0])],
            ['搬移一点', *r['relocate'], gap(r['relocate'][0])], ['2-opt', *r['two_opt'], gap(r['two_opt'][0])],
            None, ['BHK 精确最优', r['opt'], '—', '0']]


@table('tour-60', 'lrr', ['方法', '长度', '比下界多'])
def t_tour_60():
    r, a = EXP['tour_60'], EXP['alns_60']
    b = r['bound']
    g = lambda v: f'{100 * (v / b - 1):.1f}\\%'
    row = lambda name, v: [name, v, g(v)]
    return [row('就近构造', r['nn']), row('就近构造 + 2-opt', r['two_opt']), row('100 次随机起点 2-opt，取最好', r['multi_best']),
            row('模拟退火，5 次中最差', max(r['anneal'])), row('模拟退火，5 次中最好', min(r['anneal'])),
            row('禁忌搜索，期限 15', r['tabu']['15']), row('ALNS，5 次中最差', max(a[2]['best'])),
            row('ALNS，5 次中最好', min(a[2]['best'])), None, ['1-树下界', f(b), '0']]


@table('tenure', 'lrrrrrr', ['禁忌期限', *[str(k) for k in EXP['tour_60']['tabu']]])
def t_tenure():
    return [['400 轮后的最好长度', *EXP['tour_60']['tabu'].values()]]


@table('alns-settings', 'cccl', ['每次拆几个点', '起始温度', '结束温度', '5 个随机种子的结果'])
def t_alns():
    return [[f"{r['q'][0]}–{r['q'][1]}", f(r['T0']), f(r['T1']), '、'.join(map(str, r['best']))] for r in EXP['alns_60']]


@plot('alns', ['k', 'random', 'worst', 'related', 'greedy', 'regret'])
def p_alns():
    return [[k, *wd, *wr] for k, _, wd, wr in EXP['alns_60'][2]['log']]


@table('pareto', 'clcc', ['层', '路', '费用', '长度'])
def t_pareto():
    name = {(length(C, q), length(L, q)): q for q in simple_paths(L, 'A', 'F')}
    out = []
    for i, layer in enumerate(multiobj.fronts(list(name)), 1):
        if i > 1:
            out.append(None)
        out += [[i, p(name[x]), *x] for x in layer]
    return out


@table('weights', 'cccc', [r'$\lambda$ 的范围', '选中的路', '费用', '长度'])
def t_weights():
    pts = multiobj.weighted_points(C, L, 'A', 'F', [k / 200 for k in range(0, 601)])
    out, prev = [], None
    groups = []
    for lam, c, l, q in pts:
        if q != prev:
            groups.append([lam, lam, q, c, l])
            prev = q
        groups[-1][1] = lam
    cuts = [round((a[3] - b[3]) / (b[4] - a[4]), 4) for a, b in zip(groups, groups[1:])]
    lo = [0] + cuts
    for i, g in enumerate(groups):
        rng = f'${f(lo[i], 3)}<\\lambda<{f(cuts[i], 3)}$' if i < len(cuts) else f'$\\lambda>{f(lo[i], 3)}$'
        if i == 0:
            rng = f'$\\lambda<{f(cuts[0], 3)}$'
        out.append([rng, p(g[2]), g[3], g[4]])
    return out


# ---------------- 非线性、不确定与对手 ----------------
@table('descend', 'cccccccl', ['步长', *[f'第 {k} 步' for k in (0, 1, 2, 3, 5, 10)], '走势'])
def t_descend():
    note = {.1: '慢慢靠近', .3: '很快到位', .5: '来回跨过，越跨越小', .7: '越跨越远'}
    return [[f(a), *[f(convex.descend(lambda x: 3 * x - 18, 0, a, 10)[k]).replace('-', '$-$') for k in (0, 1, 2, 3, 5, 10)], t] for a, t in note.items()]


@table('barrier', 'crrrr', [r'$\mu$', '$(x_1,x_2)$', '利润', '价格给出的上界', '差'])
def t_barrier():
    out, x = [], (1, 1)
    for mu in (10, 1, .1, .01):
        x, y = convex.barrier(*network.BOARD, x, mu)
        value, bound = 5 * x[0] + 4 * x[1], 24 * y[0] + 6 * y[1]
        out.append([f(mu), f'({f(x[0], 3)}, {f(x[1], 3)})', f(value), f(bound), f(bound - value)])
    return out


@table('split', 'crrrr', ['轮次', '六城网', '下界', 'NSFNET', '下界'])
def t_split():
    rows = convex.frank_wolfe(L, DEMANDS, lambda e, x: LENGTH[e] * x * (1 + x / 4), lambda e, x: LENGTH[e] * (1 + x / 2), 200)[1]
    return [[k, *[f'{v:.2f}' for v in rows[k - 1]], *[f'{v:.1f}' for v in r]] for k, *r in EXP['split_flow']]


def booking():
    """预订几条波长：费用表，行是预订量，列是需求。"""
    return {x: [network.NOW * x + network.LATER * max(0, d - x) for _, d in network.SCENES] for x in (2, 4, 6)}


@table('criteria', 'ccccrrrr', ['预订几条', *[f'要 {d} 条' for _, d in network.SCENES], '平均', '最坏', '最好', '最大后悔'])
def t_criteria():
    cost = booking()
    best, mean, regret, _ = uncertain.criteria(cost, [q for q, _ in network.SCENES])
    bold = lambda x, name, v: f'\\textbf{{{f(v)}}}' if best[name] == x else f(v)
    return [[x, *c, bold(x, '平均最好', mean[x]), bold(x, '最坏最好', max(c)), bold(x, '最好最好', min(c)), bold(x, '后悔最小', regret[x])]
            for x, c in cost.items()]


@table('lshaped', 'ccccl', ['轮次', '预订 $x$', '下界', '上界', '新的切线'])
def t_lshaped():
    _, rows = uncertain.buy_ahead(network.NOW, network.LATER, network.SCENES)
    return [[i, f(x), f(low), f(high), f'$\\theta\\ge{f(c)}-{f(-k) if k != -1 else ""}x$' if i < len(rows) else '上下界相等，停']
            for i, (x, low, high, k, c) in enumerate(rows, 1)]


SURPRISE = [(.5, {('A', 'D'): 4}), (.5, {('A', 'E'): 4})]          # 明天要 4 条，去 D 还是去 E 各一半


def try_reserve(plan, lost=10):
    """按给定的预订量，两种情形下平均一共花多少。"""
    cap = {u: {v: 0 for v in L[u]} for u in L}
    for (u, v), x in plan.items():
        cap[u][v] = cap[v][u] = x
    short = sum(q * (d - flows.max_flow(cap, s, t, 1e-9)[0]) for q, need in SURPRISE for (s, t), d in need.items())
    return sum(COST[e] * x for e, x in plan.items()) + lost * short


@table('reserve', 'llr', ['做法', '预订（条）', '平均总费用'])
def t_reserve():
    only = [uncertain.reserve(C, COST, [(1, need)], 10)[1] for _, need in SURPRISE]
    mean = uncertain.reserve(C, COST, [(1, {k: 2 for _, need in SURPRISE for k in need})], 10)[1]
    both = {e: max(q.get(e, 0) for q in only) for e in LENGTH if any(e in q for q in only)}
    value, best = uncertain.reserve(C, COST, SURPRISE, 10)
    show = lambda plan: '，'.join(f'{e_(e)} {f(x)}' for e, x in plan.items())
    rows = [('按平均需求，D、E 各 2 条', mean), ('只为 D 准备', only[0]), ('只为 E 准备', only[1]), ('两种情形各备一套', both), ('两阶段规划', best)]
    assert abs(try_reserve(best) - value) < 1e-6
    ahead = sum(q * uncertain.reserve(C, COST, [(1, need)], 10)[0] for q, need in SURPRISE)
    return [[n, show(plan), f(try_reserve(plan))] for n, plan in rows] + [None, ['假如事先知道去哪', '—', f(ahead)]]


@table('robust', 'lrrrr', ['路', '平时', '一段变坏', '两段变坏', '三段变坏'])
def t_robust():
    worst = {q: [length(L, q) + sum(sorted((network.DETOUR[e] for e in edges_of(q)), reverse=True)[:g]) for g in range(4)]
             for q in simple_paths(L, 'A', 'F') if len(q) == 4}
    best = [uncertain.robust_path(L, network.DETOUR, 'A', 'F', g)[0] for g in range(4)]
    return [[p(q), *[f'\\textbf{{{v}}}' if v == b else v for v, b in zip(w, best)]] for q, w in worst.items()]


STORE = (1200, 100, 6)                     # 一年用几件，每次进货多少钱，每件存一年多少钱
LOTS = ([50, 60, 90, 70], 100, 1)          # 四个月的需求，每次进货多少钱，每件存一月多少钱


@table('eoq', 'rrrr', ['每次订几件', '一年的进货费', '一年的保管费', '合计'])
def t_eoq():
    d, k, h = STORE
    return [[q, f(k * d / q), f(h * q / 2), f(stock.yearly_cost(q, d, k, h))] for q in (100, 150, 200, 300, 400)]


@table('lotsize', 'lcccc', ['只考虑前几个月', '1', '2', '3', '4'])
def t_lotsize():
    best, last = dp.lot_size(*LOTS)[2]
    return [['最低费用', *best[1:]], ['最后一次在第几月进货', *last[1:]]]


@table('reorder', 'lrrr', ['不断货的把握', '90\\%', '95\\%', '99\\%'])
def t_reorder():
    r = [stock.reorder_point(36, q)[0] for q in (.9, .95, .99)]
    return [['剩几件时再订', *r], ['其中的安全库存', *[x - 36 for x in r]]]


@table('waits', 'lcccccccc', ['请求', *range(1, 9)])
def t_waits():
    a, s = network.ARRIVE, network.SERVE
    r = queues.waits(a, s)
    return [['到达', *a], ['占用', *s], ['开始', *[x for x, _ in r]], ['结束', *[y for _, y in r]], ['等待', *[x - t for (x, _), t in zip(r, a)]]]


@table('busy', 'lrrrrr', ['忙的时间占比', *[f'{x}\\%' for x in (50, 80, 90, 95, 99)]])
def t_busy():
    return [['系统里平均有几个', *[f(x / (100 - x)) for x in (50, 80, 90, 95, 99)]]]


@table('erlang', 'lrrrrr', ['波长数', *map(str, (1, 2, 4, 8, 16))])
def t_erlang():
    return [['负载', *[f(w / 2) for w in (1, 2, 4, 8, 16)]], ['被拒的比例', *[f'{100 * queues.erlang_b(w, w / 2):.1f}\\%' for w in (1, 2, 4, 8, 16)]]]


@table('erlang-need', 'lrrrrrrr', ['负载', *map(str, (1, 2, 4, 8, 16, 32, 64))])
def t_erlang_need():
    need = [queues.servers_for(a, .01) for a in (1, 2, 4, 8, 16, 32, 64)]
    return [['至少几个波长', *need], ['平均利用率', *[f'{99 * a / w:.0f}\\%' for a, w in zip((1, 2, 4, 8, 16, 32, 64), need)]]]


@table('blocking', 'lrrrrr', ['同时在用的光路（平均）', *[f(r['load']) for r in EXP['blocking']]])
def t_blocking():
    names = {'formula': '公式估算', 'convert': '仿真：最短路，处处能换波长', 'k1': '仿真：最短路，波长一致',
             'k3': '仿真：3 条候选路，波长一致', 'k5': '仿真：5 条候选路，波长一致'}
    pct = lambda x: f'{100 * x:.1f}\\%' if x > .001 else f'{100 * x:.2f}\\%'
    return [[n, *[pct(r[k]) for r in EXP['blocking']]] for k, n in names.items()]


@table('queue-check', 'lrrr', ['', '公式', '仿真：时长忽长忽短', '仿真：时长固定'])
def t_queue_check():
    r = EXP['queue_runs']
    return [['2 个波长，没有等待席：被拒的比例', f'{100 * queues.erlang_b(2, 1):.1f}\\%', f"{100 * r['lost_vary']:.1f}\\%", f"{100 * r['lost_same']:.1f}\\%"],
            ['1 个波长，可以排队：平均等待', f(queues.mean_wait(1, .8)), f(r['wait_vary']), f(r['wait_same'])]]


def offers(W=2):
    return mdp.admission(W, network.OFFERS, network.LEAVE)


@table('value', 'crrrlll', ['轮次', '$V(0)$', '$V(1)$', '$V(2)$', '空着时接', '占 1 个时接', '全满'])
def t_value():
    moves = offers()
    rows, out = mdp.value_iteration(moves, .9)[2], []
    for k in (1, 2, 5, 10, 20, 50, len(rows) - 1):
        V = rows[k - 1]
        pick = [max(moves[s], key=lambda a: round(sum(q * (r + .9 * V[t]) for q, r, t in moves[s][a]), 9)) for s in moves]
        out.append([k, *[f'{v:.2f}' for v in rows[k].values()], *pick[:2], '—'])
    return out


@table('admission', 'rrrrr', ['波长数', '只剩几个时拒绝便宜的', '有规则', '来者不拒', '多收'])
def t_admission():
    return [[r['W'], r['keep'], f"{r['smart']:.3f}", f"{r['every']:.3f}", f"{100 * (r['smart'] / r['every'] - 1):.0f}\\%"] for r in EXP['admission']]


FOUR = [q for q in sorted(simple_paths(L, 'A', 'F'), key=lambda q: (length(L, q), q)) if len(q) == 4]


def attack():
    """四条路对八根光纤：路经过被剪断的光纤，损失 1。"""
    return [[int(e in edges_of(q)) for e in LENGTH] for q in FOUR]


@table('attack', 'lcccccccc', ['我走＼对手剪', *[e_(e) for e in LENGTH]])
def t_attack():
    return [[p(q), *row] for q, row in zip(FOUR, attack())]


@table('fictitious', 'lrrrrr', ['轮次', *map(str, (1, 2, 5, 10, 100))])
def t_fictitious():
    rows = games.fictitious_play(attack(), 100)[0]
    return [['我至少要损失', *[f(rows[k - 1][0]) for k in (1, 2, 5, 10, 100)]], ['我至多会损失', *[f(rows[k - 1][1]) for k in (1, 2, 5, 10, 100)]]]


@table('shapley', 'lcccc', ['谁先谁后', *network.NEEDS_TO, '合计'])
def t_shapley():
    who = list(network.NEEDS_TO)
    cost = lambda S: max((network.NEEDS_TO[x] for x in S), default=0)
    rows = [[''.join(o), *[cost(o[:o.index(x) + 1]) - cost(o[:o.index(x)]) for x in who], cost(who)] for o in permutations(who)]
    share = games.shapley(who, cost)
    return rows + [None, ['平均', *[f(share[x]) for x in who], f(sum(share.values()))]]


# ---------------- 光网络 ----------------
@table('colgen', 'crrrl', ['轮次', '已有列数', '主问题最优值', '新增列', '含义'])
def t_colgen():
    _, _, _, rows = colgen.column_generation(L, DEMANDS, W)
    note = ['一条路都没有，全部拒绝', '每条业务只有最短路可用', '没有更划算的路，停止']
    return [[i + 1, n, f(v), k, note[i]] for i, (n, v, k) in enumerate(rows)]


@table('colgen-nsf', 'rrrrrr', ['业务数', '轮数', '最终列数', '有价格的链路', '下界', '最好可行值'])
def t_colgen_nsf():
    out = []
    for r in EXP['rwa']:
        a = min(100 * x + y for x, y in r['alns'])
        out.append([r['n'], len(r['rounds']), r['rounds'][-1][0], f(r['priced']), f(r['bound']), a])
    return out


@table('ksp-nsf', 'crrr', ['$K$', '按到达次序', '短业务优先', '长业务优先'])
def t_ksp_nsf():
    cell = lambda x: f'{x[0]}（{x[1]:,}）'
    return [[k, *map(cell, v)] for k, v in EXP['rwa'][1]['ksp'].items()]


@table('pipeline', 'lrrr', ['步骤', '拒绝条数', '已放业务总长', '目标值'])
def t_pipeline():
    r = EXP['rwa'][1]
    row = lambda name, x: [name, x[0], f'{x[1]:,}', f'{100 * x[0] + x[1]:,}']
    best = min(r['alns'], key=lambda x: 100 * x[0] + x[1])
    return [row('$K=1$，首次命中', r['ksp']['1'][0]), row('$K=5$，首次命中', r['ksp']['5'][0]),
            row('再用分层图搜索补漏', r['patched']), row('改为搜索处理次序 500 轮', r['order']),
            row('改为 ALNS 4000 轮', best), None, ['列生成下界', '—', '—', f"{f(r['bound'])}"]]


def layered_state():
    """分层图一章的占用状态：三条光纤各有一个波长被占。"""
    free = rwa.free_table(L, W)
    for e, w in [(('A', 'B'), 0), (('B', 'E'), 1), (('B', 'D'), 1)]:
        free[e] &= ~(1 << w)
    return free


@table('layered-candidates', 'lcccc', ['候选路', '长度', r'$\lambda_1$ 全程空闲', r'$\lambda_2$ 全程空闲', '结论'])
def t_layered_cand():
    free, out = layered_state(), []
    for q in ksp.yen(L, 'A', 'F', 4):
        ok = [all(free[e] >> w & 1 for e in edges_of(q)) for w in (0, 1)]
        l = length(L, q)
        out.append([p(q), l, *['是' if x else '否' for x in ok],
                    '超过 13' if any(ok) and l > 13 else ('可用' if any(ok) else '没有共同波长')])
    return out


def layered_trace(reach=13, regen=('B', 'E'), price=1):
    free = layered_state()
    h = shortest.dijkstra(L, 'F')[0]
    heap, kept, out, i, tick = [(h['A'], w, 0, 0, (('A', w),)) for w in range(W)], {}, [], 0, W
    name = lambda x: f'({x[0]}, $\\lambda_{x[1] + 1}$)'
    while heap:
        key, _, cost, seg, path = heappop(heap)
        i += 1
        v, w = path[-1]
        if v == 'F':
            out.append([i, name(path[-1]), key, f'({cost}, {seg})', '到达终点，停'])
            return out, path
        old = kept.setdefault((v, w), [])
        if any(labels.dominates(o, (cost, seg)) for o in old):
            out.append([i, name(path[-1]), key, f'({cost}, {seg})', '被支配，丢弃'])
            continue
        old.append((cost, seg))
        moves = [(cost + l, seg + l, path + ((u, w),)) for u, l in L[v].items()
                 if free[edge(v, u)] >> w & 1 and seg + l <= reach and u != 'A']
        if v in regen and v != 'A' and path[-2][0] != v:
            moves += [(cost + price, 0, path + ((v, x),)) for x in range(W)]
        new = []
        for c2, s2, q2 in moves:
            if not any(labels.dominates(o, (c2, s2)) for o in kept.get(q2[-1], ())):
                heappush(heap, (c2 + h[q2[-1][0]], tick, c2, s2, q2))
                tick += 1
                new.append(f'{name(q2[-1])}({c2}, {s2})')
        out.append([i, name(path[-1]), key, f'({cost}, {seg})', '，'.join(new) or '无处可走'])
    return out, None


@table('layered', 'ccccl', ['次序', '状态', '键', '(代价, 本段长)', '扩展出的标签'])
def t_layered():
    return layered_trace()[0]


TRAP = undirected({('S', 'M'): 5, ('S', 'V'): 3, ('V', 'M'): 1, ('V', 'T'): 4})


@table('trap', 'clccl', ['轮次', '不许重复的城市', '搜到的路', '代价', '走了回头路吗'])
def t_trap():
    """分层图一章的四城陷阱：逐轮调用书中的 layer_search，与 layered 的外层循环同步。"""
    bit = {v: 1 << i for i, v in enumerate(TRAP)}
    names, out = ['S'], []
    while True:
        c, path, _ = layered.layer_search(TRAP, rwa.free_table(TRAP, 1), 1, 'S', 'T', 6, ('M',), 1, bit, 0, sum(bit[v] for v in names))
        cities = layered.physical(path)
        twice = [v for v in dict.fromkeys(cities) if cities.count(v) > 1]
        out.append([len(out) + 1, '、'.join(names), p(cities), c, f"{'、'.join(twice)} 走了两次" if twice else '没有，停'])
        if not twice:
            return out
        names += twice


@table('complete', 'lrrrr', ['要求', '实际有解', 'KSP，$K=5$', 'KSP，$K=20$', '分层图搜索'])
def t_complete():
    return [[r['kind'], r['solvable'], r['ksp']['5'], r['ksp']['20'], r['layered']] for r in EXP['complete']]


@table('scale', 'rrrrr', ['城市数', '状态数', '标签中位数', '标签最大值', '最多搜几轮'])
def t_scale():
    out = []
    for n in (50, 100, 200):
        rs = [r for r in EXP['scale'] if r['n'] == n]
        made = sorted(x for r in rs for x in r['made'])
        out.append([n, f'{16 * n:,}', f'{made[len(made) // 2]:,}', f'{made[-1]:,}', max(r['rounds'] for r in rs)])
    return out


def regen_plans():
    """再生器一章：d4、d5、d6 带保护，单段最长 9。返回 (各选最短, 联合最优)。"""
    choices = [regen.options(L, *network.DEMANDS[d], 9) for d in ('d4', 'd5', 'd6')]
    return [c[0] for c in choices], regen.share_ilp(L, choices)[1], choices


@table('regen-options', 'lllcllcl',
       ['业务', '主路', '最短的备路', '长', '在哪再生', '联合选出的备路', '长', '在哪再生'])
def t_regen_options():
    one, two, _ = regen_plans()
    rows = [[d, p(a[0]), p(a[1]), length(L, a[1]), '、'.join(a[3]), p(b[1]), length(L, b[1]), '、'.join(b[3])]
            for d, a, b in zip(('d4', 'd5', 'd6'), one, two)]
    assert all(a[0] == b[0] and not a[2] and not b[2] for a, b in zip(one, two))
    n = lambda plan, share: f'{sum(regen.regen_count(plan, share).values())} 台'
    return rows + [None, ['各自专用', '', '', '', n(one, False), '', '', n(two, False)],
                   ['允许共用', '', '', '', n(one, True), '', '', n(two, True)]]


@table('regen-faults', 'llccc', ['断掉的光纤', '启用谁的备路', 'C', 'D', 'E'])
def t_regen_faults():
    one, _, _ = regen_plans()
    rows = [['、'.join(map(e_, edges_of(o[0]))), d, *[int(v in o[3]) for v in 'CDE']] for d, o in zip(('d4', 'd5', 'd6'), one)]
    cols = list(zip(*[r[2:] for r in rows]))
    return rows + [None, ['相加（专用）', '', *map(sum, cols)], ['取最大（共用）', '', *map(max, cols)]]


@table('regen-nsf', 'rrrrrr', ['单段上限', '专用', '共用', '联合选路', '总长（各选最短）', '总长（联合）'])
def t_regen_nsf():
    return [[r['reach'], r['own'], r['shared'], r['joint'], f"{r['span']:,}", f"{r['joint_span']:,}"] for r in EXP['regen']]


def flow_plans():
    """端口一节：八条小流量的直达、贪心，以及拆掉 f6、f3 再放回后的方案。"""
    D = bhk.closure(L)[0]
    greedy = groom.greedy(D, network.CAP, network.FLOWS)
    after = tuple(dict(x) for x in greedy)
    groom.remove(after, network.FLOWS, ['f6', 'f3'])
    for d in ('f6', 'f3'):
        groom.insert(D, network.CAP, *after, d, network.FLOWS[d])
    return groom.direct(D, network.CAP, network.FLOWS), greedy, after


def flow_route(state, d):
    """把经过的光路编号还原成城市序列。"""
    ends, _, route = state
    at, out = network.FLOWS[d][0], [network.FLOWS[d][0]]
    for k in route[d]:
        u, v = ends[k]
        at = v if at == u else u
        out.append(at)
    return p(out)


@table('flows', 'lccll', ['业务', '流量', '直达', '贪心', '拆掉 f6、f3 再放回'])
def t_flows():
    plans = flow_plans()
    rows = [[d, network.FLOWS[d][2], *[flow_route(s, d) for s in plans]] for d in network.FLOWS]
    return rows + [None, ['端口数', '', *[groom.check(None, network.CAP, network.FLOWS, s) for s in plans]]]


@table('city-ports', 'lccccccc', ['城市', *'ABCDEF', '合计'])
def t_city_ports():
    both = [groom.city_ports(v, network.CAP, network.FLOWS) for v in 'ABCDEF']
    return [['起落流量', *[a for a, _ in both], sum(a for a, _ in both)],
            ['至少几个端口', *[b for _, b in both], sum(b for _, b in both)]]


@table('groom-nsf', 'lrrr', ['做法', *[f'{n} 条业务' for n in (100, 200, 300)]])
def t_groom_nsf():
    pick = lambda n, toll: [r for r in EXP['groom'] if r['n'] == n and r['toll'] == toll]
    N = (100, 200, 300)
    span = lambda xs: str(min(xs)) if min(xs) == max(xs) else f'{min(xs)}–{max(xs)}'
    solver = {r['n']: r for r in SOLVER}
    return [['只合并两端相同的业务', *[pick(n, 1)[0]['direct'] for n in N]],
            ['ALNS，搭车免费', *[pick(n, 0)[0]['alns'] for n in N]],
            ['贪心，按占用分摊', *[pick(n, 1)[0]['greedy'] for n in N]],
            ['ALNS，按占用分摊', *[span([r['alns'] for r in pick(n, 1)]) for n in N]],
            ['求解器，限时一分钟', *[solver[n]['ports'] for n in N]], None,
            ['下界：逐城计数', *[pick(n, 1)[0]['bound'] for n in N]],
            ['下界：求解器证明', *[solver[n]['bound'] for n in N]]]


@table('groom-small', 'l' + 'c' * 10, ['第几组', *range(1, 11)])
def t_groom_small():
    R = EXP['groom_small']
    return [['整数规划（最优）', *[r['best'] for r in R]], ['ALNS', *[r['alns'] for r in R]], ['下界', *[r['bound'] for r in R]]]


@table('compare', 'lrrr', ['方法', *[f"{r['n']} 条业务" for r in EXP['rwa']]])
def t_compare():
    R = EXP['rwa']
    cell = lambda x: f'{x[0]}（{x[1]:,}）'
    best = lambda r: min(r['alns'], key=lambda x: 100 * x[0] + x[1])
    return [['KSP，$K=1$', *[cell(r['ksp']['1'][0]) for r in R]], ['KSP，$K=5$', *[cell(r['ksp']['5'][0]) for r in R]],
            ['分层图逐条搜索', *[cell(r['layered']['无再生']) for r in R]],
            ['KSP $K=5$ + 分层图补漏', *[cell(r['patched']) for r in R]],
            ['KSP $K=5$ + 次序搜索', *[cell(r['order']) for r in R]], ['KSP $K=5$ + ALNS', *[cell(best(r)) for r in R]]]


@table('gaps', 'lrrr', ['', *[f"{r['n']} 条业务" for r in EXP['rwa']]])
def t_gaps():
    R = EXP['rwa']
    best = [min(100 * x + y for x, y in r['alns']) for r in R]
    return [['列生成下界', *[f"{f(r['bound'])}" for r in R]], ['ALNS 目标值', *best],
            ['差距', *[f"{100 * (b - r['bound']) / b:.1f}\\%" for b, r in zip(best, R)]]]


@table('reach', 'rrrrr', ['距离上限', '五条候选全超长', 'KSP 拒绝', '分层图拒绝', '分层图可再生拒绝'])
def t_reach():
    return [[r['reach'], r['impossible'], r['ksp'], r['layered'], r['layered_regen']] for r in EXP['reach']]


@table('rsa', 'crrr', ['$K$', '按到达次序', '宽业务优先', '占用量小的优先'])
def t_rsa():
    return [[r['K'], *[f'{a}（{b}）' for a, b in r['rows']]] for r in EXP['rsa']]


# ---------------- 附录 ----------------
@table('network', 'lcccccccc', ['边', *[e_(e) for e in LENGTH]])
def t_network():
    return [['长度（百公里）', *LENGTH.values()], ['费用（万元／月）', *COST.values()]]


@table('nsf', 'lclclc', ['链路', '长度', '链路', '长度', '链路', '长度'])
def t_nsf():
    items = [(e_(e), w) for e, w in network.NSF_LENGTH.items()]
    return [[x for it in items[i::7] for x in it] for i in range(7)]
