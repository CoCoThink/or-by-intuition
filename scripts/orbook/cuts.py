"""割平面：背包的覆盖割，以及巡回问题的断圈割（违反哪条，才加哪条）。"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix
from .flows import max_flow, min_cut


# [covercut]
def cover_cuts(width, gain, room):
    """背包的线性松弛，反复加覆盖割。返回每轮的 (上限, 解, 新割)，割是不能全选的一组。"""
    n, A, b, rows = len(width), [list(width)], [room], []
    while True:
        r = linprog([-g for g in gain], A_ub=A, b_ub=b, bounds=(0, 1))
        over = [c for k in range(2, n + 1) for c in combinations(range(n), k)
                if sum(width[i] for i in c) > room]                    # 放不下的组合
        slack = lambda c: len(c) - 1 - sum(r.x[i] for i in c)          # 至多选“个数 − 1”个
        cut = min(over, key=slack, default=None)
        if cut is None or slack(cut) > -1e-9:
            rows.append((-r.fun, r.x, None))
            return rows
        rows.append((-r.fun, r.x, cut))
        A.append([int(i in cut) for i in range(n)])
        b.append(len(cut) - 1)
# [/covercut]


# [subtour]
def subtour_bound(D):
    """巡回的线性松弛：先只要求每座城市连两条边，再逐条补上被违反的断圈约束。

    返回 (下界, 边的取值, 每轮的 (目标值, 新割))。
    """
    V = list(D)
    E = [(a, b) for i, a in enumerate(V) for b in V[i + 1:]]
    A = lil_matrix((len(V), len(E)))
    for j, (a, b) in enumerate(E):
        A[V.index(a), j] = A[V.index(b), j] = 1
    rules, rows = [LinearConstraint(A.tocsr(), 2, 2)], []
    while True:
        r = milp([D[a][b] for a, b in E], constraints=rules, bounds=Bounds(0, 1))
        x = {e: v for e, v in zip(E, r.x) if v > 1e-7}
        cap = {v: {} for v in V}
        for (a, b), v in x.items():
            cap[a][b] = cap[b][a] = v
        fresh = set()
        for t in V[1:]:                      # 起点与每座城市之间，割上至少要有 2
            total, _, room = max_flow(cap, V[0], t, tiny=1e-7)
            if total < 2 - 1e-6:
                fresh.add(frozenset(min_cut(cap, room, V[0], tiny=1e-7)[0]))
        fresh = sorted(fresh, key=sorted)
        rows.append((r.fun, fresh))
        if not fresh:
            return r.fun, x, rows
        for S in fresh:
            cross = [[int((a in S) != (b in S)) for a, b in E]]
            rules.append(LinearConstraint(cross, 2, np.inf))
# [/subtour]
