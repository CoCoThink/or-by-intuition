"""项目计划与排序：关键路径、赶工、三点估计，以及单机、流水线和多队并行的次序。"""
from __future__ import annotations
from itertools import permutations
from math import erf, sqrt
from scipy.optimize import linprog


# [cpm]
def critical_path(tasks):
    """tasks: {工序: (天数, 紧前工序)}，先做的写在前。返回 (工期, 最早开始, 最晚开始)。"""
    early, late = {}, {}
    for j, (_, before) in tasks.items():     # 顺推：等紧前工序全部做完
        early[j] = max((early[i] + tasks[i][0] for i in before), default=0)
    total = max(early[j] + d for j, (d, _) in tasks.items())
    for j in reversed(tasks):                # 倒推：不能耽误任何一道紧后工序
        after = [late[k] for k, (_, before) in tasks.items() if j in before]
        late[j] = min(after, default=total) - tasks[j][0]
    return total, early, late
# [/cpm]


# [crash]
def crash(tasks, rush, deadline):
    """rush[j] = (最多压缩几天, 每天多少钱)。返回 (赶工费, 压缩天数)，来不及则为 None。"""
    J, n = list(tasks), len(tasks)           # 变量：n 个开始时间，再加 n 个压缩天数
    start = {j: k for k, j in enumerate(J)}
    cut = {j: n + k for k, j in enumerate(J)}
    A, b = [], []

    def rule(terms, right):                  # 添一条约束：Σ 系数 × 变量 <= right
        A.append([terms.get(k, 0) for k in range(2 * n)])
        b.append(right)

    for k, (d, before) in tasks.items():
        rule({start[k]: 1, cut[k]: -1}, deadline - d)      # 开始 + 天数 − 压缩 <= 期限
        for i in before:                     # 紧前工序做完才能开始
            rule({start[i]: 1, cut[i]: -1, start[k]: -1}, -tasks[i][0])
    box = [(0, None)] * n + [(0, rush[j][0]) for j in J]
    r = linprog([0] * n + [rush[j][1] for j in J], A_ub=A, b_ub=b, bounds=box)
    return None if r.status == 2 else (r.fun, {j: r.x[cut[j]] for j in J})
# [/crash]


def three_point(a, m, b):
    """乐观、最可能、悲观三个估计 -> 均值与方差。"""
    return (a + 4 * m + b) / 6, ((b - a) / 6) ** 2


def normal_cdf(z):
    return (1 + erf(z / sqrt(2))) / 2


# [simulateplan]
def simulate_plan(tasks, guess, deadline, rounds, rng):
    """按三点估计随机抽取每道工序的天数，重算工期。返回 (平均工期, 按期完成的比例)。"""
    total = on_time = 0
    for _ in range(rounds):
        days = {}
        for j, (_, before) in tasks.items():
            a, m, b = guess[j]
            x = rng.betavariate(1 + 4 * (m - a) / (b - a), 1 + 4 * (b - m) / (b - a))
            days[j] = (a + (b - a) * x, before)
        t = critical_path(days)[0]
        total += t
        on_time += t <= deadline
    return total / rounds, on_time / rounds
# [/simulateplan]


def finish_times(jobs, order):
    """一台机器按 order 依次加工，返回各任务的完成时刻。"""
    t, out = 0, {}
    for j in order:
        t += jobs[j]
        out[j] = t
    return out


# [johnson]
def johnson(jobs):
    """jobs: {任务: (第一道用时, 第二道用时)}。先短进、后短出。"""
    first = sorted((j for j, (a, b) in jobs.items() if a <= b), key=lambda j: jobs[j][0])
    last = sorted((j for j, (a, b) in jobs.items() if a > b), key=lambda j: -jobs[j][1])
    return first + last


def flow_shop(jobs, order):
    """第二道要等本任务的第一道，也要等上一任务的第二道。返回 (总完工时刻, 甘特图)。"""
    one = two = 0
    chart = []
    for j in order:
        a, b = jobs[j]
        start = max(one + a, two)
        chart.append((j, one, one + a, start, start + b))
        one, two = one + a, start + b
    return two, chart
# [/johnson]


# [lpt]
def longest_first(times, teams):
    """把任务从长到短排好，依次交给当前最闲的一队。返回 (完工时刻, 分工, 下界)。"""
    load, plan = [0] * teams, [[] for _ in range(teams)]
    for t in sorted(times, reverse=True):
        k = min(range(teams), key=load.__getitem__)
        load[k] += t
        plan[k].append(t)
    return max(load), plan, max(max(times), -(-sum(times) // teams))
# [/lpt]


def best_split(times, teams):
    """穷举最优分工，只用于核对。"""
    best = sum(times)

    def go(i, load):
        nonlocal best
        if max(load) >= best:
            return
        if i == len(times):
            best = max(load)
            return
        for k in range(teams):
            if load[k] not in load[:k]:      # 负载相同的队不必重复试
                load[k] += times[i]
                go(i + 1, load)
                load[k] -= times[i]

    go(0, [0] * teams)
    return best


def best_order(jobs, score):
    return min((score(o), o) for o in permutations(jobs))
