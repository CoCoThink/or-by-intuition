"""排队：逐个推算等待、M/M/c 与 Erlang 公式、离散事件仿真。"""
from __future__ import annotations
from heapq import heappop, heappush
from itertools import combinations
from math import prod
from .graph import edge, edges_of
from .ksp import yen
from .rwa import free_table
from .shortest import shortest


# [lindley]
def waits(arrive, serve):
    """一个窗口，先来先服务。返回每位的 (开始, 结束)。"""
    out, free = [], 0
    for a, s in zip(arrive, serve):
        start = max(a, free)                 # 要么自己先到，要么等前一位办完
        free = start + s
        out.append((start, free))
    return out
# [/lindley]


# [erlang]
def erlang_b(servers, load):
    """没有地方等：全忙时来的请求被拒绝。load = 到达率 × 平均占用时间。返回被拒的概率。"""
    b = 1.0
    for c in range(1, servers + 1):          # 从 0 条波长开始，一条一条加
        b = load * b / (c + load * b)
    return b


def erlang_c(servers, load):
    """可以排队：到达时要等待的概率。要求 load < servers。"""
    b = erlang_b(servers, load)
    return servers * b / (servers - load * (1 - b))
# [/erlang]


def mean_wait(servers, load):
    """平均等待时间，以一次服务的平均时长为单位。"""
    return erlang_c(servers, load) / (servers - load)


def servers_for(load, target):
    """被拒概率不超过 target 至少要几条波长。"""
    c = 0
    while erlang_b(c, load) > target:
        c += 1
    return c


# [simulate]
def simulate(servers, load, hold, rounds, rng, room=0):
    """事件驱动的仿真：堆里只放“谁在什么时候结束”。hold(rng) 抽取占用时间，平均为 1。

    room 是等待席的个数。返回 (被拒的比例, 被接收者的平均等待)。
    """
    now, busy, line, lost, waited = 0.0, [], [], 0, 0.0
    for _ in range(rounds):
        now += rng.expovariate(load)         # 下一个请求到达
        while busy and busy[0] <= now:       # 先处理在它之前结束的
            end = heappop(busy)
            if line:
                came = line.pop(0)
                waited += end - came
                heappush(busy, end + hold(rng))
        if len(busy) < servers:
            heappush(busy, now + hold(rng))
        elif len(line) < room:
            line.append(now)
        else:
            lost += 1
    return lost / rounds, waited / (rounds - lost)
# [/simulate]


def dynamic_blocking(adj, W, load, K, calls, rng, skip=2000, convert=False):
    """光路请求随到随走：端点均匀抽取，候选路首次命中，结束后释放。返回被拒的比例。

    convert=True 表示每座城市都能换波长，此时只要求沿途每根光纤各有一个空闲波长。
    """
    nodes, routes, free = sorted(adj), {}, free_table(adj, W)
    now, busy, lost = 0.0, [], 0
    lowest = lambda m: (m & -m).bit_length() - 1
    for k in range(calls + skip):            # 前 skip 个请求只用来把网络装到常态，不计入统计
        now += rng.expovariate(load)
        while busy and busy[0][0] <= now:
            for e, w in heappop(busy)[2]:
                free[e] |= 1 << w
        s, t = sorted(rng.sample(nodes, 2))
        end = now + rng.expovariate(1)       # 接不接都先抽好，各种方法面对的是同一串请求
        if (s, t) not in routes:
            routes[s, t] = [edges_of(p) for p in yen(adj, s, t, K)]
        for links in routes[s, t]:
            same = -1
            for e in links:
                same &= free[e]
            if same or convert and all(free[e] for e in links):
                used = [(e, lowest(free[e] if convert else same)) for e in links]
                for e, w in used:
                    free[e] &= ~(1 << w)
                heappush(busy, (end, k, used))
                break
        else:
            lost += k >= skip
    return lost / calls


def fixed_point(adj, W, load, rounds=300):
    """只走最短路时的估算：每根光纤单独套 Erlang 公式，再按上下游的拒绝率打折，反复迭代。"""
    routes = [edges_of(shortest(adj, s, t)[1]) for s, t in combinations(sorted(adj), 2)]
    each, B = load / len(routes), {edge(u, v): 0.0 for u in adj for v in adj[u]}
    for _ in range(rounds):
        offered = {e: 0.0 for e in B}
        for links in routes:
            for e in links:
                offered[e] += each * prod(1 - B[f] for f in links if f != e)
        B = {e: (B[e] + erlang_b(W, offered[e])) / 2 for e in B}
    return 1 - sum(prod(1 - B[e] for e in links) for links in routes) / len(routes)
