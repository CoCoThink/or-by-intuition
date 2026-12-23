"""动态规划：分阶段倒推、背包、资源分配和逐月进货。"""
from __future__ import annotations
from math import inf


# [backward]
def backward(adj, layers):
    """layers 依次是各阶段的城市。返回 {城市: (到终点的最短长度, 下一站)}，从终点往回算。"""
    best = {v: (0, None) for v in layers[-1]}
    for here, there in reversed(list(zip(layers, layers[1:]))):
        for u in here:
            best[u] = min((adj[u][v] + best[v][0], v) for v in there if v in adj[u])
    return best
# [/backward]


# [knapsack]
def knapsack(width, gain, room):
    """table[i][r]：只看前 i 条业务、有 r 格可用时的最大收益。返回 (最优值, 选中的, 表)。"""
    table = [[0] * (room + 1)]
    for w, g in zip(width, gain):
        old = table[-1]                      # 这条不装，照抄；装，就少 w 格、多收 g
        take = lambda r: old[r - w] + g if r >= w else 0
        table.append([max(old[r], take(r)) for r in range(room + 1)])
    chosen, r = [], room
    for i in reversed(range(len(width))):    # 倒推：值变了，说明装了第 i 条
        if table[i + 1][r] != table[i][r]:
            chosen.append(i)
            r -= width[i]
    return table[-1][room], chosen[::-1], table
# [/knapsack]


def allocate(gains, total):
    """gains[k][x]：第 k 处分到 x 份的收益，不要求越分越少。返回 (最优值, 各处份数)。"""
    best = {0: (0, ())}
    for g in gains:
        new = {}
        for used, (v, plan) in best.items():
            for x in range(min(len(g) - 1, total - used) + 1):
                new[used + x] = max(new.get(used + x, (-inf, ())), (v + g[x], plan + (x,)))
        best = new
    return max(best.values())


# [lotsize]
def lot_size(need, setup, hold):
    """逐月需求已知，每次进货付 setup，每件存一月付 hold。返回 (最低费用, 进货方案, 表)。"""
    n = len(need)
    best, last = [0] + [inf] * n, [None] * (n + 1)
    for j in range(1, n + 1):                # best[j]：恰好满足前 j 个月的最低费用
        for i in range(1, j + 1):            # 最后一次在第 i 月进货，管到第 j 月
            keep = sum(hold * (k - i) * need[k - 1] for k in range(i, j + 1))
            if best[i - 1] + setup + keep < best[j]:
                best[j], last[j] = best[i - 1] + setup + keep, i
    plan, j = [], n
    while j:
        plan.append((last[j], j, sum(need[last[j] - 1:j])))
        j = last[j] - 1
    return best[n], plan[::-1], (best, last)
# [/lotsize]
