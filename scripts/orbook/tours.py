"""巡回问题上的启发式：邻域搜索、模拟退火、禁忌搜索与 ALNS。

巡回写成节点元组，首尾隐含相连；距离 D[a][b] 对称。
"""
from __future__ import annotations
from collections import Counter
from itertools import permutations
from math import exp, inf
import random


def tour_length(D, tour):
    return sum(D[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


def nn_tour(D, start):
    nodes = list(D) if isinstance(D, dict) else range(len(D))
    tour, left = [start], set(nodes) - {start}
    while left:
        v = min(left, key=lambda x: (D[tour[-1]][x], x))
        tour.append(v)
        left.remove(v)
    return tuple(tour)


def best_tour(D):
    nodes = sorted(D)
    return min((tour_length(D, (nodes[0], *p)), (nodes[0], *p)) for p in permutations(nodes[1:]))


# [moves]
def swap_moves(tour):
    """相邻交换：把第 i、i+1 位对调。起点固定，邻居共 n-2 个。"""
    for i in range(1, len(tour) - 1):
        yield ('swap', i), tour[:i] + (tour[i + 1], tour[i]) + tour[i + 2:]


def two_opt_moves(tour):
    """2-opt：把 i..j 段反转，等于换掉两条边。"""
    n = len(tour)
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            yield ('rev', i, j), tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]


def relocate_moves(tour):
    """搬移：取出一个点，插到别处。"""
    n = len(tour)
    for i in range(1, n):
        rest = tour[:i] + tour[i + 1:]
        for j in range(1, n):
            if j != i:
                yield ('move', i, j), rest[:j] + (tour[i],) + rest[j:]
# [/moves]


# [descent]
def descend(D, tour, moves):
    """最速下降：每轮扫完整个邻域，走最好的一步；没有改进就停。"""
    now, history = tour_length(D, tour), []
    while True:
        value, name, nxt = min((tour_length(D, t), m, t) for m, t in moves(tour))
        history.append((now, tour, value, name))
        if value >= now:
            return now, tour, history
        now, tour = value, nxt
# [/descent]


# [fast2opt]
def fast_two_opt(D, tour):
    """增量计算的 2-opt：每个邻居只看四条边，O(1)。"""
    tour, n = list(tour), len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
                if D[a][c] + D[b][d] < D[a][b] + D[c][d] - 1e-9:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    improved = True
    return tuple(tour)
# [/fast2opt]


# [anneal]
def anneal(D, tour, rounds, T0, T1, rng):
    """模拟退火：变差 Δ 时以 exp(-Δ/T) 的概率接受，T 按几何速度下降。"""
    n, tour = len(tour), list(tour)
    now = best = tour_length(D, tuple(tour))
    keep = tuple(tour)
    for k in range(rounds):
        T = T0 * (T1 / T0) ** (k / rounds)
        i, j = sorted(rng.sample(range(1, n), 2))
        a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
        delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
        if delta <= 0 or rng.random() < exp(-delta / T):
            tour[i:j + 1] = reversed(tour[i:j + 1])
            now += delta
            if now < best:
                best, keep = now, tuple(tour)
    return best, keep
# [/anneal]


# [tabu]
def tabu_search(D, tour, rounds, tenure):
    """相邻交换 + 禁忌表：刚对调过的一对点，tenure 轮内不许再对调。"""
    now = best = tour_length(D, tour)
    keep, until, history = tour, {}, []
    for k in range(1, rounds + 1):
        options = []
        for (_, i), t in swap_moves(tour):
            pair = frozenset((tour[i], tour[i + 1]))
            value = tour_length(D, t)
            banned = until.get(pair, 0) >= k
            options.append((value, tuple(sorted(pair)), t, banned))
        allowed = [o for o in options if not o[3] or o[0] < best]   # 特赦
        if not allowed:
            break
        value, pair, nxt, _ = min(allowed)
        history.append((k, now, options, pair, value))
        tour, now = nxt, value               # 哪怕变差也走
        until[frozenset(pair)] = k + tenure
        if now < best:
            best, keep = now, tour
    return best, keep, history
# [/tabu]


def tabu_two_opt(D, tour, rounds, tenure, rng, sample=None):
    """2-opt 邻域的禁忌搜索；禁忌对象是刚删掉的边，不许马上加回来。"""
    n, tour = len(tour), list(tour)
    now = best = tour_length(D, tuple(tour))
    keep, until = tuple(tour), {}
    trace = [now]
    for k in range(1, rounds + 1):
        pick = None
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if sample and rng.random() > sample:
                    continue
                a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
                delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
                if pick is not None and delta >= pick[0]:
                    continue
                e1, e2 = frozenset((a, c)), frozenset((b, d))
                if (until.get(e1, 0) >= k or until.get(e2, 0) >= k) and now + delta >= best:
                    continue
                pick = (delta, i, j, frozenset((a, b)), frozenset((c, d)))
        if pick is None:
            continue
        delta, i, j, r1, r2 = pick
        tour[i:j + 1] = reversed(tour[i:j + 1])
        now += delta
        until[r1] = until[r2] = k + tenure
        if now < best:
            best, keep = now, tuple(tour)
        trace.append(now)
    return best, keep, trace


# [destroy]
def random_removal(D, tour, q, rng):
    return set(rng.sample(tour[1:], q))


def worst_removal(D, tour, q, rng):
    """拆掉“绕路最多”的点；次序上加一点随机，避免每次拆同一批。"""
    n = len(tour)
    saving = {tour[i]: D[tour[i - 1]][tour[i]] + D[tour[i]][tour[(i + 1) % n]]
              - D[tour[i - 1]][tour[(i + 1) % n]] for i in range(1, n)}
    ranked = sorted(saving, key=lambda v: -saving[v] * rng.uniform(0.7, 1.3))
    return set(ranked[:q])


def related_removal(D, tour, q, rng):
    """拆掉彼此靠近的一片点，它们之间最可能重新排出好次序。"""
    seed = rng.choice(tour[1:])
    return set(sorted(tour[1:], key=lambda v: D[seed][v])[:q])
# [/destroy]


# [repair]
def insertion_costs(D, tour, v):
    n = len(tour)
    gaps = [(i + 1, tour[i], tour[(i + 1) % n]) for i in range(n)]
    return sorted((D[a][v] + D[v][b] - D[a][b], pos) for pos, a, b in gaps)


def greedy_insert(D, tour, out):
    """每次挑全局最便宜的插入。"""
    while out:
        cost, pos, v = min((*insertion_costs(D, tour, v)[0], v) for v in sorted(out))
        tour = tour[:pos] + (v,) + tour[pos:]
        out = out - {v}
    return tour


def regret_insert(D, tour, out):
    """先插“错过最佳位置损失最大”的点：遗憾值 = 次好 - 最好。"""
    while out:
        rank = []
        for v in sorted(out):
            c = insertion_costs(D, tour, v)
            rank.append((c[0][0] - c[1][0], c[0][0], c[0][1], v))
        _, _, pos, v = min(rank)
        tour = tour[:pos] + (v,) + tour[pos:]
        out = out - {v}
    return tour
# [/repair]


# [alns]
def alns(D, tour, rounds, rng, q=(3, 8), rho=0.2, segment=50, T0=5.0, T1=0.05):
    destroy = [random_removal, worst_removal, related_removal]
    repair = [greedy_insert, regret_insert]
    wd, wr = [1.0] * len(destroy), [1.0] * len(repair)
    score, used = Counter(), Counter()
    now = best = tour_length(D, tour)
    keep, log = tour, []
    for k in range(rounds):
        i = rng.choices(range(len(destroy)), wd)[0]
        j = rng.choices(range(len(repair)), wr)[0]
        out = destroy[i](D, tour, rng.randint(*q), rng)
        new = repair[j](D, tuple(v for v in tour if v not in out), out)
        value, T, gain = tour_length(D, new), T0 * (T1 / T0) ** (k / rounds), 0
        if value < best:
            best, keep, gain = value, new, 9          # 刷新纪录
        elif value < now:
            gain = 4                                  # 比当前好
        elif value > now and rng.random() < exp((now - value) / T):
            gain = 1                                  # 变差但被接受
        if value <= now or gain:
            tour, now = new, value
        for key in (('d', i), ('r', j)):
            score[key] += gain
            used[key] += 1
        if (k + 1) % segment == 0:                    # 一段结束，更新权重
            for w, tag in ((wd, 'd'), (wr, 'r')):
                for x in range(len(w)):
                    if used[tag, x]:
                        mean = score[tag, x] / used[tag, x]
                        w[x] = max(0.05, (1 - rho) * w[x] + rho * mean)
            log.append((k + 1, best, tuple(wd), tuple(wr)))
            score.clear()
            used.clear()
    return best, keep, log
# [/alns]
