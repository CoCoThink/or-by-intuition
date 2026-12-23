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


# “再生器与端口”一章的八条小流量：（两端，流量），一条光路的容量是 4。
FLOWS = {'f1': ('D', 'E', 2), 'f2': ('E', 'F', 2), 'f3': ('A', 'D', 1), 'f4': ('B', 'D', 3),
         'f5': ('A', 'E', 2), 'f6': ('C', 'F', 1), 'f7': ('B', 'C', 3), 'f8': ('A', 'B', 3)}
CAP = 4


# ---- 运筹基础各章的手算例子 ----
# 板卡：两种板卡的单位利润；电力、槽位的单耗；两种资源的总量。
BOARD = ([5, 4], [[6, 4], [1, 2]], [24, 6])

# 维修站：在各城设站的开办费；每座城市 8（百公里）以内要有一座。
SITE_FEE = {'A': 5, 'B': 6, 'C': 3, 'D': 3, 'E': 4, 'F': 2}
SITE_REACH = 8

# 一根光纤剩下 10 格频隙，四条业务来抢：宽度与收益。
CALLS = {'a': (6, 10), 'b': (5, 8), 'c': (5, 7), 'd': (3, 4)}
SLOTS = 10

# 此刻每根光纤上空闲的波长数，最大流用。
SPARE = {('A', 'B'): 3, ('A', 'C'): 4, ('B', 'D'): 3, ('B', 'E'): 1,
         ('C', 'D'): 2, ('C', 'E'): 2, ('D', 'F'): 3, ('E', 'F'): 5}

# 备用板卡的调运：三座仓库的存量，三座城市的缺口，运费按最短距离。
STOCK = {'A': 4, 'C': 3, 'F': 3}
SHORT = {'B': 2, 'D': 4, 'E': 4}

# 四名工程师到四座机房检修各要几小时。
CREW = ['甲', '乙', '丙', '丁']
HOURS = [[8, 5, 7, 3], [7, 3, 2, 9], [4, 3, 7, 5], [9, 8, 5, 9]]       # 列依次为 B、C、D、E

# 开通一条光路的七道工序：天数、紧前工序。
TASKS = {'a': (2, ''), 'b': (6, ''), 'c': (5, 'a'), 'd': (3, 'a'), 'e': (2, 'bd'), 'f': (2, 'c'), 'g': (3, 'ef')}
TASK_NAME = {'a': '现场勘察', 'b': '采购设备', 'c': '敷设光缆', 'd': '机房改造', 'e': '安装设备', 'f': '光缆熔接', 'g': '联调测试'}
RUSH = {'a': (0, 0), 'b': (2, 3), 'c': (2, 4), 'd': (1, 2), 'e': (0, 0), 'f': (1, 2), 'g': (1, 6)}      # 最多压缩几天，每天多少钱
GUESS = {'a': (1, 2, 3), 'b': (4, 5.5, 10), 'c': (4, 4.5, 8), 'd': (2, 3, 4),
         'e': (1, 2, 3), 'f': (1, 2, 3), 'g': (2, 3, 4)}               # 乐观、最可能、悲观

# 一台熔接机、四个任务：用时、期限（小时）、权重。
JOBS = {'甲': (4, 6, 1), '乙': (2, 12, 1), '丙': (6, 11, 6), '丁': (3, 15, 2)}

# 四处断点的抢修：熔接用时、测试用时（小时）。
REPAIRS = {'甲': (4, 5), '乙': (2, 1), '丙': (6, 3), '丁': (3, 6)}

# 明年的波长需求：（概率，条数）；预订每条 3，临时加租每条 5。
SCENES = [(.3, 2), (.5, 4), (.2, 6)]
NOW, LATER = 3, 5

# 每段光缆检修时可能多绕的长度，鲁棒最短路用。
DETOUR = {('A', 'B'): 1, ('A', 'C'): 2, ('B', 'D'): 1, ('B', 'E'): 5,
          ('C', 'D'): 3, ('C', 'E'): 2, ('D', 'F'): 1, ('E', 'F'): 2}

# 八个请求的到达时刻与占用时长（分钟）。
ARRIVE = [0, 1, 2, 3, 8, 9, 10, 14]
SERVE = [2, 1, 3, 1, 2, 1, 1, 2]

# 接不接：每一步各类请求到达的概率与收益；一条占用在每一步结束的概率。
OFFERS = {'贵': (.2, 10), '便宜': (.4, 3)}
LEAVE = .2


# 近道悖论：四座城市，路段的用时随车数变化；x 是这一段上的车数。
ROADS = {'SU': lambda x: x, 'UT': lambda x: 5, 'SV': lambda x: 5, 'VT': lambda x: x, 'UV': lambda x: 0}
ROUTES = [('SU', 'UT'), ('SV', 'VT'), ('SU', 'UV', 'VT')]              # 最后一条走新修的近道

# 三家合用一条光缆 A–B–E–F，各自需要通到哪里（百公里）。
NEEDS_TO = {'甲': 3, '乙': 9, '丙': 12}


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
