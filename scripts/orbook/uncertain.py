"""不确定下的决策：准则对比、两阶段随机规划与切割法、鲁棒最短路。"""
from __future__ import annotations
from math import inf, prod
import numpy as np
from scipy.optimize import linprog
from .graph import edge
from .shortest import shortest


# [criteria]
def criteria(cost, prob):
    """cost[方案][情形] 越小越好。返回各准则选中的方案，以及完全信息的价值。"""
    S = range(len(prob))
    ideal = [min(c[s] for c in cost.values()) for s in S]    # 事先知道情形时的费用
    mean = {x: sum(p * v for p, v in zip(prob, c)) for x, c in cost.items()}
    regret = {x: max(c[s] - ideal[s] for s in S) for x, c in cost.items()}
    pick = lambda score: min(score, key=score.get)
    best = {'最坏最好': pick({x: max(c) for x, c in cost.items()}),
            '最好最好': pick({x: min(c) for x, c in cost.items()}),
            '后悔最小': pick(regret), '平均最好': pick(mean)}
    return best, mean, regret, min(mean.values()) - sum(p * v for p, v in zip(prob, ideal))
# [/criteria]


# [pairwise]
def pairwise_weights(M):
    """M[i][j]：标准 i 的重要程度是 j 的几倍。返回 (权重, 一致性比率)，后者不宜超过 0.1。"""
    n = len(M)
    mean = [prod(row) ** (1 / n) for row in M]               # 每行的几何平均
    w = [x / sum(mean) for x in mean]
    top = sum(sum(M[i][j] * w[j] for j in range(n)) / w[i] for i in range(n)) / n
    chance = {3: .58, 4: .90, 5: 1.12, 6: 1.24}[n]           # 随手乱填时的平均偏差
    return w, (top - n) / (n - 1) / chance
# [/pairwise]


# [rollback]
def rollback(node):
    """决策树：('选', {名称: 子树}) 取最大，('碰', [(概率, 子树)]) 取平均，数字就是收益。"""
    if not isinstance(node, tuple):
        return node
    kind, kids = node
    if kind == '选':
        return max(map(rollback, kids.values()))
    return sum(p * rollback(k) for p, k in kids)
# [/rollback]


# [lshaped]
def buy_ahead(now, later, scenes, tol=1e-9):
    """先以单价 now 买 x，不够再以 later 补。用切线逼近“以后平均要补多少钱”。

    scenes: [(概率, 需求)]。返回最好的 x，以及每轮的 (x, 下界, 上界, 切线斜率, 切线截距)。
    """
    cuts, rows, best = [], [], (inf, None)
    while True:                              # 主问题：变量是 x 与估计的补买费 θ >= 0
        r = linprog([now, 1], A_ub=[[k, -1] for k, _ in cuts] or None,
                    b_ub=[-c for _, c in cuts] or None, bounds=[(0, None), (0, None)])
        x, low = r.x[0], r.fun
        short = [(p, d) for p, d in scenes if d > x]
        k = -later * sum(p for p, _ in short)                # 多买一单位，平均少补多少
        c = later * sum(p * d for p, d in short)
        best = min(best, (now * x + k * x + c, x))
        rows.append((x, low, best[0], k, c))
        if best[0] - low <= tol:
            return best[1], rows
        cuts.append((k, c))
# [/lshaped]


# [twostage]
def reserve(adj, price, scenes, lost):
    """先按 price 预订各光纤的容量，看到需求后再选路；送不到的每单位付 lost。

    scenes: [(概率, {(起点, 终点): 需求})]。全部写进一个线性规划，返回 (期望费用, 预订量)。
    """
    links = sorted({edge(u, v) for u in adj for v in adj[u]})
    hops = [(u, v) for u in adj for v in adj[u]]
    cost, equal, limit = [price[e] for e in links], [], []   # 前几个变量是预订量
    for p, need in scenes:                   # 每种情形各有一套流量，共用同一份预订
        used = [{j: -1} for j in range(len(links))]          # 流量之和 − 预订量 <= 0
        for (s, t), d in need.items():
            flow = {a: len(cost) + k for k, a in enumerate(hops)}      # 各弧流量的编号
            miss = len(cost) + len(hops)     # 没送到多少
            cost += [0] * len(hops) + [p * lost]
            for v in adj:                    # 流出 − 流入 + 没送到的 = 需求
                row = {k: (a[0] == v) - (a[1] == v) for a, k in flow.items() if v in a}
                row[miss] = (v == s) - (v == t)
                equal.append((row, d * row[miss]))
            for a, k in flow.items():
                used[links.index(edge(*a))][k] = 1
        limit += [(row, 0) for row in used]
    left = lambda rs: np.array([[row.get(k, 0) for k in range(len(cost))] for row, _ in rs])
    right = lambda rs: [b for _, b in rs]
    r = linprog(cost, left(limit), right(limit), left(equal), right(equal))
    return r.fun, {e: x for e, x in zip(links, r.x) if x > 1e-9}
# [/twostage]


# [robustpath]
def robust_path(adj, extra, s, t, gamma):
    """每段可能多走 extra[e]，但最多 gamma 段同时变坏。返回 (最坏情况的长度, 路)。"""
    best = (inf, None)
    for theta in {0, *extra.values()}:       # 枚举“一份保险多少钱”，每次一个最短路
        over = lambda u, v: max(0, extra[edge(u, v)] - theta)
        g = {u: {v: w + over(u, v) for v, w in n.items()} for u, n in adj.items()}
        d, p = shortest(g, s, t)
        best = min(best, (d + gamma * theta, p))
    return best
# [/robustpath]
