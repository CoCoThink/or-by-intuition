"""单纯形法：用分数运算的“字典”写法，每一步都能与书上的手算逐行对照。

一行就是一个等式：基变量 = 常数 + Σ 系数 × 非基变量，存成 {1: 常数, 变量名: 系数}。
"""
from __future__ import annotations
from fractions import Fraction as Q
from math import floor, inf


def dictionary(c, A, b):
    """max c·x，A x <= b，x >= 0 的起始字典：目标行，以及每种资源的剩余 s1、s2……"""
    goal = {1: Q(0), **{f'x{j}': Q(v) for j, v in enumerate(c, 1)}}
    rows = {f's{i}': {1: Q(r), **{f'x{j}': -Q(v) for j, v in enumerate(a, 1)}} for i, (a, r) in enumerate(zip(A, b), 1)}
    return goal, rows


# [simplex]
def pivot(goal, rows, enter, leave):
    """enter 进基，leave 出基：从 leave 那一行解出 enter，再代入其余各行。"""
    row = rows.pop(leave)
    a = row.pop(enter)
    new = {v: -k / a for v, k in row.items()}
    new[leave] = 1 / a
    for r in [goal, *rows.values()]:
        k = r.pop(enter)
        for v, x in new.items():
            r[v] = r.get(v, 0) + k * x
    rows[enter] = new


def simplex(goal, rows, bland=False):
    """就地把字典改到最优，返回每一步的（进基，出基，步长）。常数必须都不为负。"""
    path = []
    while True:
        good = [v for v, k in goal.items() if v != 1 and k > 0]
        if not good:
            return path                      # 没有能抬高目标的变量，已经最优
        enter = min(good) if bland else max(good, key=goal.get)
        limit = {v: -r[1] / r[enter] for v, r in rows.items() if r[enter] < 0}
        if not limit:
            raise ValueError('目标可以无限增大')
        leave = min(sorted(limit), key=limit.get)      # 谁最先降到 0，谁出去
        path.append((enter, leave, limit[leave]))
        pivot(goal, rows, enter, leave)
# [/simplex]


# [twophase]
def two_phase(c, A, b, bland=False):
    """常数有负数时，先求“最少欠多少” x0，欠 0 才有解。返回 (目标行, 各行) 或 None。"""
    goal, rows = dictionary(c, A, b)
    worst = min(rows, key=lambda v: rows[v][1])
    if rows[worst][1] < 0:
        for r in rows.values():
            r['x0'] = Q(1)                   # 每条约束都允许先欠 x0
        owe = {1: Q(0), 'x0': Q(-1), **{v: Q(0) for v in goal if v != 1}}
        pivot(owe, rows, 'x0', worst)        # 欠得最多的一行换出去，常数就都不为负了
        simplex(owe, rows, bland)
        if owe[1] < 0:
            return None
        if 'x0' in rows:                     # x0 等于 0 却还在基里，换出去
            pivot(owe, rows, next(v for v, k in rows['x0'].items() if v != 1 and k), 'x0')
        for r in rows.values():
            del r['x0']
        goal = rewrite(goal, rows)
    simplex(goal, rows, bland)
    return goal, rows
# [/twophase]


def rewrite(expr, rows):
    """把一个表达式里的基变量全部换成非基变量。"""
    out = {1: Q(0), **{v: Q(0) for v in next(iter(rows.values())) if v != 1}}
    for v, k in expr.items():
        for u, x in (rows[v] if v in rows else {v: Q(1)}).items():
            out[u] = out.get(u, 0) + k * x
    return out


def point(rows, names):
    """读出当前顶点：基变量取常数，非基变量取 0。"""
    return [rows[v][1] if v in rows else Q(0) for v in names]


# [ranging]
def resource_range(rows, s):
    """资源 s 可以增减多少，而这套插法（基）仍然可行。多给 d 单位，相当于让 s 取 -d。"""
    up = [r[1] / r[s] for r in rows.values() if r.get(s, 0) > 0]
    down = [r[1] / r[s] for r in rows.values() if r.get(s, 0) < 0]
    return max(down, default=-inf), min(up, default=inf)


def profit_range(goal, rows, x):
    """变量 x 的单位利润可以增减多少，而最优插法不变。"""
    if x not in rows:
        return -inf, -goal[x]
    up = [-goal[v] / k for v, k in rows[x].items() if v != 1 and k > 0]
    down = [-goal[v] / k for v, k in rows[x].items() if v != 1 and k < 0]
    return max(down, default=-inf), min(up, default=inf)
# [/ranging]


# [dualsimplex]
def dual_simplex(goal, rows):
    """目标行已无正系数，却有常数为负（某条约束被违反）时用它修复。"""
    path = []
    while True:
        leave = min(rows, key=lambda v: rows[v][1])    # 欠得最多的一行
        if rows[leave][1] >= 0:
            return path
        loss = {v: -goal[v] / k for v, k in rows[leave].items() if v != 1 and k > 0}
        if not loss:
            raise ValueError('没有可行解')
        enter = min(loss, key=loss.get)                # 补上缺口，利润损失最少的
        path.append((enter, leave, loss[enter]))
        pivot(goal, rows, enter, leave)
# [/dualsimplex]


# [gomory]
def gomory(goal, rows):
    """挑一个取小数的基变量，由它那一行造一条割，再用对偶单纯形修复，直到全是整数。"""
    cuts = []
    while True:
        frac = [v for v in sorted(rows) if rows[v][1].denominator > 1]
        if not frac:
            return cuts
        row = rows[frac[0]]
        cut = {v: -k - floor(-k) for v, k in row.items() if v != 1}
        cut[1] = floor(row[1]) - row[1]      # 常数为负：当前的小数解违反它
        rows[f'g{len(cuts) + 1}'] = dict(cut)
        cuts.append((frac[0], row[1], cut))
        dual_simplex(goal, rows)
# [/gomory]
