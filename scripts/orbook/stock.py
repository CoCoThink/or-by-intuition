"""库存：经济订货量、报童和再订货点。逐月进货的动态规划见 dp.py。"""
from __future__ import annotations
from math import exp, sqrt


# [eoq]
def eoq(demand, setup, hold):
    """一年用 demand 件，每次进货付 setup，每件存一年付 hold。返回 (最好的批量, 年费用)。"""
    q = sqrt(2 * setup * demand / hold)
    return q, yearly_cost(q, demand, setup, hold)


def yearly_cost(q, demand, setup, hold):
    return setup * demand / q + hold * q / 2          # 进货费 + 平均存 q/2 件的保管费
# [/eoq]


# [newsvendor]
def newsvendor(over, under, scenes):
    """多备一件亏 over，少备一件亏 under。取累计概率首次达到临界比的需求量。"""
    ratio, total = under / (over + under), 0
    for d, p in sorted(scenes):
        total += p
        if total >= ratio - 1e-12:
            return d, ratio
# [/newsvendor]


def poisson(mean, n):
    """泊松分布取 0 到 n 的概率。"""
    out = [exp(-mean)]
    for k in range(1, n + 1):
        out.append(out[-1] * mean / k)
    return out


def reorder_point(mean, level):
    """到货前的需求服从泊松分布时，使不断货的概率达到 level 的最小再订货点。"""
    total = 0
    for r, p in enumerate(poisson(mean, int(mean + 12 * sqrt(mean)) + 1)):
        total += p
        if total >= level:
            return r, total


# [simstock]
def simulate_stock(q, r, lead, rate, rounds, rng, review=0):
    """每次来一件需求；库存加在途降到 r 就订 q 件，lead 天后到。返回不断货的周期所占比例。

    review=0 表示随时盘点；review=1 表示每天只在收盘时看一次，发现时往往已经低于 r。
    """
    now, stock, coming, cycles, bad, dry, seen = 0.0, r + q, [], 0, 0, False, 0
    while cycles < rounds:
        now += rng.expovariate(rate)
        while review and seen + review <= now:                 # 到了盘点的时刻
            seen += review
            if stock + q * len(coming) <= r:
                coming.append(seen + lead)
        while coming and coming[0] <= now:                     # 到货，一个周期结束
            coming.pop(0)
            cycles, bad, dry, stock = cycles + 1, bad + dry, False, stock + q
        stock -= 1                                             # 可以欠货，到货后补上
        dry |= stock < 0
        if not review and stock + q * len(coming) == r:
            coming.append(now + lead)
    return 1 - bad / cycles
# [/simstock]
