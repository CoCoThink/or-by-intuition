"""全书数值基线：六城网、六条业务与 NSFNET。正文印出的数字都从这里复算。

改动任何一个数，都要重跑 scripts/build_generated.py 与 scripts/check_teaching_claims.py。
"""
from __future__ import annotations
import math
import random
from .graph import undirected

# ---- 六城网：主线例子 ----
# 长度单位为百公里，费用单位为万元／月。
LENGTH = {('A', 'B'): 3, ('A', 'C'): 6, ('B', 'D'): 6, ('B', 'E'): 6,
          ('C', 'D'): 7, ('C', 'E'): 5, ('D', 'F'): 4, ('E', 'F'): 3}
COST = {('A', 'B'): 2, ('A', 'C'): 1, ('B', 'D'): 6, ('B', 'E'): 4,
        ('C', 'D'): 4, ('C', 'E'): 2, ('D', 'F'): 1, ('E', 'F'): 4}
COORD = {'A': (0, 2), 'B': (2, 4), 'C': (2, 0), 'D': (6, 4), 'E': (6, 0), 'F': (8, 2)}
NODES = tuple(COORD)
L = undirected(LENGTH)
C = undirected(COST)

# 六条业务按到达顺序编号；每条光纤有两个波长。
DEMANDS = {'d1': ('A', 'F'), 'd2': ('A', 'D'), 'd3': ('A', 'E'),
           'd4': ('A', 'B'), 'd5': ('B', 'F'), 'd6': ('C', 'E')}
W = 2


def straight(v, t='F'):
    """直线距离：任何光缆都不会比它更短。"""
    return math.dist(COORD[v], COORD[t])


# ---- NSFNET：14 节点 21 链路，放大实验用 ----
_NSF = [(1, 2, 11), (1, 3, 16), (1, 8, 28), (2, 3, 6), (2, 4, 10), (3, 6, 20), (4, 5, 6),
        (4, 11, 24), (5, 6, 11), (5, 7, 8), (6, 10, 12), (6, 13, 20), (7, 8, 7), (8, 9, 7),
        (9, 10, 9), (9, 12, 5), (9, 14, 5), (11, 12, 8), (11, 14, 8), (12, 13, 3), (13, 14, 3)]
NSF_LENGTH = {(u, v): w for u, v, w in _NSF}
NSF = undirected(NSF_LENGTH)


# 第 24 章的八条小流量：（两端，流量），一条光路的容量是 4。
FLOWS = {'f1': ('D', 'E', 2), 'f2': ('E', 'F', 2), 'f3': ('A', 'D', 1), 'f4': ('B', 'D', 3),
         'f5': ('A', 'E', 2), 'f6': ('C', 'F', 1), 'f7': ('B', 'C', 3), 'f8': ('A', 'B', 3)}
CAP = 4


def nsf_demands(n, seed=1):
    """n 条随机业务，端点均匀抽取；种子固定，结果可复现。"""
    rng = random.Random(seed)
    nodes = sorted(NSF)
    return {f'q{i:03d}': tuple(rng.sample(nodes, 2)) for i in range(1, n + 1)}


def random_points(n=60, seed=7, side=100):
    """平面随机点与取整后的欧氏距离，用于巡回实验。"""
    rng = random.Random(seed)
    pts = [(rng.uniform(0, side), rng.uniform(0, side)) for _ in range(n)]
    D = [[round(math.dist(a, b)) for b in pts] for a in pts]
    return pts, D


def grid_graph(rows, cols, seed=3, low=1, high=20):
    """带随机整数边权的网格图，用于堆与 A* 的规模实验。"""
    rng = random.Random(seed)
    edges = {}
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges[u, u + 1] = rng.randint(low, high)
            if r + 1 < rows:
                edges[u, u + cols] = rng.randint(low, high)
    return undirected(edges)


def planar_net(n, seed):
    """n 个随机城市：最小生成树保证连通，再从短到长补光纤，直到平均每城三条。"""
    rng = random.Random(seed)
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    far = lambda e: math.dist(pts[e[0]], pts[e[1]])
    pairs = sorted(((i, j) for j in range(n) for i in range(j)), key=far)
    group, chosen = list(range(n)), []
    for i, j in pairs:                       # Kruskal：两端不在同一组才加
        if group[i] != group[j]:
            a, b = group[i], group[j]
            group = [a if g == b else g for g in group]
            chosen.append((i, j))
    tree = set(chosen)
    chosen += [e for e in pairs if e not in tree][:n // 2 + 1]
    return undirected({e: max(1, round(100 * far(e))) for e in chosen})
