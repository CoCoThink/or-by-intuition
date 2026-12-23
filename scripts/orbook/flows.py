"""网络流：最大流与最小割、最小费用流、运输与指派，以及走遍每条边的巡线。"""
from __future__ import annotations
from collections import deque
from heapq import heappush, heappop
from itertools import combinations
from math import inf
from .graph import arcs
from .shortest import bellman_ford


# [maxflow]
def max_flow(cap, s, t, tiny=0):
    """cap[u][v]：弧容量。每次在残量图上取段数最少的增广路。返回 (总量, 记录, 残量图)。"""
    room = {u: dict(n) for u, n in cap.items()}
    for u in cap:
        for v in cap[u]:
            room[v].setdefault(u, 0)         # 反向弧，起初没有可退的流量
    total, rows = 0, []
    while True:
        prev, queue = {s: None}, deque([s])
        while queue and t not in prev:       # 广度优先：先到的段数最少
            u = queue.popleft()
            for v, r in sorted(room[u].items()):
                if r > tiny and v not in prev:
                    prev[v] = u
                    queue.append(v)
        if t not in prev:
            return total, rows, room
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        path = tuple(reversed(path))
        push = min(room[u][v] for u, v in arcs(path))
        for u, v in arcs(path):
            room[u][v] -= push
            room[v][u] += push               # 以后可以沿反向退回来
        total += push
        rows.append((path, push))
# [/maxflow]


# [mincut]
def min_cut(cap, room, s, tiny=0):
    """残量图里从 s 还能到的城市在一边，其余在另一边；中间的光纤都已用满。"""
    side, todo = {s}, [s]
    while todo:
        u = todo.pop()
        for v, r in room[u].items():
            if r > tiny and v not in side:
                side.add(v)
                todo.append(v)
    return side, [(u, v) for u in cap for v in cap[u] if u in side and v not in side]
# [/mincut]


# [mincostflow]
def min_cost_flow(arcs_, s, t, need=inf):
    """arcs_: {(u, v): (容量, 单价)}，单价不为负。每次沿残量图中最便宜的路送。

    返回 (送出量, 总费用, 各弧流量, 每次的路、量与单价)。
    """
    flow, sent, paid, rows = dict.fromkeys(arcs_, 0), 0, 0, []
    while sent < need:
        room = {v: {} for a in (*arcs_, (s, t)) for v in a}
        for (u, v), (c, w) in arcs_.items():
            if flow[u, v] < c and not flow.get((v, u)):
                room[u][v] = c - flow[u, v], w         # 还能再送
            if flow[u, v]:
                room[v][u] = flow[u, v], -w            # 退回一单位，就退回它的运费
        price = {u: {v: w for v, (_, w) in n.items()} for u, n in room.items()}
        dist, prev = bellman_ford(price, s)
        if t not in dist:
            break
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        path = tuple(reversed(path))
        push = min(need - sent, *(room[u][v][0] for u, v in arcs(path)))
        for u, v in arcs(path):
            if flow.get((v, u)):                       # 对面有流量，先退
                flow[v, u] -= push
            else:
                flow[u, v] += push
        sent, paid = sent + push, paid + push * dist[t]
        rows.append((path, push, dist[t]))
    return sent, paid, flow, rows
# [/mincostflow]


def transport(cost, supply, demand):
    """运输问题：加一个总源、一个总汇，就是最小费用流。返回 (总费用, {(仓库, 城市): 数量}, 记录)。"""
    net = {('源', ('仓', i)): (a, 0) for i, a in supply.items()}
    net.update({(('城', j), '汇'): (b, 0) for j, b in demand.items()})
    net.update({(('仓', i), ('城', j)): (min(a, b), cost[i][j]) for i, a in supply.items() for j, b in demand.items()})
    sent, paid, flow, rows = min_cost_flow(net, '源', '汇')
    assert sent == min(sum(supply.values()), sum(demand.values()))
    return paid, {(u[1], v[1]): x for (u, v), x in flow.items() if x and u != '源' and v != '汇'}, rows


def cheapest_cell(cost, supply, demand):
    """最小元素法：总是先用当前最便宜的一格，给出一个起始方案。"""
    left, need, plan = dict(supply), dict(demand), {}
    for _, i, j in sorted((cost[i][j], i, j) for i in supply for j in demand):
        x = min(left[i], need[j])
        if x:
            plan[i, j] = x
            left[i] -= x
            need[j] -= x
    return sum(cost[i][j] * x for (i, j), x in plan.items()), plan


def vogel(cost, supply, demand):
    """伏格尔法：先满足“最便宜与次便宜相差最大”的一行或一列，给出一个较好的起始方案。"""
    left, need, plan = dict(supply), dict(demand), {}
    while any(left.values()) and any(need.values()):
        I, J = [i for i in left if left[i]], [j for j in need if need[j]]
        lines = [[(cost[i][j], i, j) for j in J] for i in I] + [[(cost[i][j], i, j) for i in I] for j in J]
        gap = lambda line: line[0][0] if len(line) == 1 else sorted(line)[1][0] - min(line)[0]
        _, i, j = min(max(lines, key=gap))
        plan[i, j] = x = min(left[i], need[j])
        left[i] -= x
        need[j] -= x
    return sum(cost[i][j] * x for (i, j), x in plan.items()), plan


# [cellprices]
def cell_prices(cost, plan, first):
    """由“用到的格子，城市价 − 仓库价 = 运费”逐个推出价格；first 仓库的价格定为 0。"""
    u, v = {first: 0}, {}
    while len(u) + len(v) < len({i for i, _ in plan}) + len({j for _, j in plan}):
        for i, j in plan:
            if i in u:
                v[j] = u[i] + cost[i][j]
            elif j in v:
                u[i] = v[j] - cost[i][j]
    return u, v
# [/cellprices]


# [hungarian]
def assign(cost):
    """cost[i][j]：第 i 人做第 j 件事的代价。返回 (总代价, 每人的任务, 行价, 列价)。"""
    n = len(cost)
    row, col = [0] * n, [0] * n              # 始终保持 cost[i][j] >= row[i] + col[j]
    owner = [None] * n                       # owner[j]：第 j 件事由谁做
    for i in range(n):                       # 逐人加入，每次走一条最短增广路
        slack, back, done = [inf] * n, [None] * n, set()
        who, j0 = i, None
        while who is not None:
            for j in range(n):
                if j not in done:
                    d = cost[who][j] - row[who] - col[j]
                    if d < slack[j]:
                        slack[j], back[j] = d, j0
            j1 = min((j for j in range(n) if j not in done), key=slack.__getitem__)
            step = slack[j1]                 # 价格恰好调到出现下一个 0
            row[i] += step
            for j in done:
                row[owner[j]] += step
                col[j] -= step
            slack = [x - step if j not in done else x for j, x in enumerate(slack)]
            done.add(j1)
            who, j0 = owner[j1], j1
        while j0 is not None:                # 沿来路改派：每人让出旧任务，接新任务
            owner[j0] = i if back[j0] is None else owner[back[j0]]
            j0 = back[j0]
    job = [owner.index(i) for i in range(n)]
    return sum(cost[i][job[i]] for i in range(n)), job, row, col
# [/hungarian]


def greedy_assign(cost):
    """反复挑剩下的格子里代价最小的一格。"""
    n, job, used = len(cost), {}, set()
    for c, i, j in sorted((cost[i][j], i, j) for i in range(n) for j in range(n)):
        if i not in job and j not in used:
            job[i] = j
            used.add(j)
    return sum(cost[i][j] for i, j in job.items()), [job[i] for i in range(n)]


# [postman]
def postman(adj, D):
    """每条光缆至少走一遍再回到起点：把度数为奇数的城市两两配对，配对之间多走一遍。"""
    total = sum(w for u in adj for v, w in adj[u].items() if u < v)
    odd = [v for v in adj if len(adj[v]) % 2]

    def pair(left):                          # 第一个城市与谁配对，逐个试
        if not left:
            return 0, ()
        a, rest = left[0], left[1:]
        return min((D[a][b] + c, ((a, b), *p)) for b in rest
                   for c, p in [pair([x for x in rest if x != b])])

    extra, pairs = pair(odd)
    return total + extra, total, pairs
# [/postman]
