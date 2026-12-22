#!/usr/bin/env python3
"""第 24 章端口问题的求解器记录：限时求解 NSFNET 上的整数规划，写入 book/data/port-solver.json。

python3 scripts/port_solver.py [--limit 60]    三种规模并行，约一分钟

限时求解的结果与机器快慢有关，所以单独记录，不参与 run_experiments.py --check。
但记下的端口数都有方案，下界都已证明，换机器只会更紧或更松，不会变成错的。
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import ceil
from pathlib import Path
from orbook import groom, network
from run_experiments import GROOM_SIZES, port_flows

OUT = Path(__file__).resolve().parents[1] / 'book/data/port-solver.json'


def case(job):
    n, limit = job
    flat = {u: {v: 0 for v in network.NSF} for u in network.NSF}          # 只数光路，不计长度
    _, lights, bound, proved = groom.groom_ilp(flat, 10, port_flows(n), new=1, time_limit=limit)
    return dict(n=n, limit=limit, ports=2 * sum(lights.values()), bound=2 * ceil(bound - 1e-6), proved=proved)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=60)
    limit = ap.parse_args().limit
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(case, [(n, limit) for n in GROOM_SIZES]))
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n')
    print(*rows, sep='\n')
