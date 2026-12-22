"""用 scipy 的 HiGHS 求小规模 LP / 整数规划，给出可证明的最优值；另有教学用分支定界。"""
from __future__ import annotations
from math import floor, inf
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from .graph import edges_of, length, simple_paths


# [lpdemo]
def board_lp(power=24, slots=6):
    """max 5x1+4x2；linprog 只会求最小，所以目标取负。"""
    r = linprog(c=[-5, -4], A_ub=[[6, 4], [1, 2]], b_ub=[power, slots], bounds=(0, None))
    return -r.fun, r.x, -r.ineqlin.marginals     # 最优值、解、每种资源的影子价格
# [/lpdemo]


# [bnb]
def branch_and_bound(c, A, b):
    """max c·x, A x <= b, x 为非负整数。先深后广，返回最优解与搜索树记录。"""
    best, keep, tree = -inf, None, []
    stack = [('根', [(0, None)] * len(c))]
    while stack:
        name, box = stack.pop()
        r = linprog([-v for v in c], A_ub=A, b_ub=b, bounds=box)
        if r.status == 2:
            tree.append((name, None, None, '不可行'))
            continue
        value, x = -r.fun, r.x
        frac = [i for i, v in enumerate(x) if abs(v - round(v)) > 1e-6]
        if value <= best + 1e-9:
            tree.append((name, value, x, '界不够好，剪掉'))
        elif not frac:
            best, keep = value, [round(v) for v in x]
            tree.append((name, value, x, '整数解，更新纪录'))
        else:
            i = frac[0]
            lo, hi = box[i]
            up, down = list(box), list(box)
            down[i] = (lo, floor(x[i]))
            up[i] = (floor(x[i]) + 1, hi)
            tree.append((name, value, x, f'按 x{i + 1} 分支'))
            stack.append((f'{name}→x{i + 1}≤{floor(x[i])}', down))
            stack.append((f'{name}→x{i + 1}≥{floor(x[i]) + 1}', up))
    return best, keep, tree
# [/bnb]


def rwa_ilp(adj, demands, W, routes=None, penalty=100, time_limit=30):
    """路径 × 波长的 0-1 模型：最小化总长 + penalty × 被拒业务数。"""
    cols, cost = [], []
    for d, (s, t) in demands.items():
        for p in (routes[d] if routes else simple_paths(adj, s, t)):
            for w in range(W):
                cols.append((d, p, w))
                cost.append(length(adj, p) - penalty)
    rows = {}
    for j, (d, p, w) in enumerate(cols):
        rows.setdefault(('d', d), []).append(j)
        for e in edges_of(p):
            rows.setdefault(('e', e, w), []).append(j)
    from scipy.sparse import lil_matrix
    A = lil_matrix((len(rows), len(cols)))
    for i, js in enumerate(rows.values()):
        A[i, js] = 1
    r = milp(cost, constraints=LinearConstraint(A.tocsr(), -np.inf, 1), bounds=Bounds(0, 1),
             integrality=np.ones(len(cols)), options={'time_limit': time_limit})
    pick = {cols[j][0]: cols[j][1:] for j in range(len(cols)) if r.x[j] > 0.5}
    total = sum(length(adj, p) for p, _ in pick.values())
    return total, len(demands) - len(pick), pick, r
