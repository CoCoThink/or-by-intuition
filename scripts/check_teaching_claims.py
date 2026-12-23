#!/usr/bin/env python3
"""核对正文印出的数字：执行 %@ 注释中的表达式，结果必须出现在旁边的正文里。

写法：在段落旁加一行  %@ f"长度 {spl('A','F')}"
表达式返回字符串或字符串列表；每个字符串都要在附近（前 6 行、后 14 行）的正文里原样出现。
"""
from __future__ import annotations
from pathlib import Path
import sys
import tables
from fractions import Fraction
from orbook import groom, milp, regen, rwa, tours
from orbook.bhk import *            # noqa: F401,F403  供表达式使用
from orbook.disjoint import *       # noqa: F401,F403
from orbook.graph import *          # noqa: F401,F403
from orbook.layered import *          # noqa: F401,F403
from orbook.ksp import *            # noqa: F401,F403
from orbook.labels import *         # noqa: F401,F403
from orbook.lagrangian import *     # noqa: F401,F403
from orbook.multiobj import *       # noqa: F401,F403
from orbook.network import *        # noqa: F401,F403
from orbook.rwa import *            # noqa: F401,F403
from orbook.shortest import *       # noqa: F401,F403
from orbook.tours import *          # noqa: F401,F403
from orbook import (colgen, convex, cuts, dp, flows, games, mdp, modeling, queues, schedule, simplex,   # noqa: F401  按模块名使用
                    stock, trees, uncertain)

BOOK = Path(__file__).resolve().parents[1] / 'book'
EXP, P = tables.EXP, tables.p
sp = lambda s, t: shortest(L, s, t)[1]
spl = lambda s, t: shortest(L, s, t)[0]


def priced_len(d, mu):
    """业务 d 在“长度 + 价格”下的最短综合价。"""
    g = {u: {v: w + mu.get(edge(u, v), 0) for v, w in n.items()} for u, n in L.items()}
    return shortest(g, *DEMANDS[d])[0]


def repaired(row):
    """板卡问题的最后一步再加一条约束（剩余写成 s1、s2 的式子），用对偶单纯形修复，返回 (目标行, 各行)。"""
    goal, rows = tables.board_final()
    rows['s3'] = {v: Fraction(k) for v, k in row.items()}
    simplex.dual_simplex(goal, rows)
    return goal, rows


def plan_len(which):
    return rwa.summary(L, DEMANDS, dict(zip('abc', tables.three_plans()))[which])[1]


def check_file(path):
    lines, count, errors = path.read_text().splitlines(), 0, []
    for i, line in enumerate(lines):
        if not line.startswith('%@'):
            continue
        text = lambda part: [x for x in part if not x.startswith('%')]
        body = '\n'.join(text(lines[:i])[-6:] + text(lines[i + 1:])[:14])
        where = f'{path.relative_to(BOOK)}:{i + 1}'
        try:
            want = eval(line[2:].strip(), globals())   # noqa: S307  表达式来自本仓库
        except Exception as e:                         # noqa: BLE001
            errors.append(f'{where}：表达式出错 {type(e).__name__}: {e}')
            continue
        for w in [want] if isinstance(want, str) else want:
            count += 1
            if w not in body:
                errors.append(f'{where}：算得“{w}”，附近的正文里没有')
    return count, errors


if __name__ == '__main__':
    total, bad = 0, []
    for f in sorted([*BOOK.glob('chapters/*.tex'), *BOOK.glob('exercises/*.tex')]):
        n, e = check_file(f)
        total += n
        bad += e
    print('\n'.join(bad))
    if bad:
        sys.exit(f'{len(bad)} 处数字与复算不符（共核对 {total} 处）')
    print(f'正文数字与复算一致：{total} 处')
