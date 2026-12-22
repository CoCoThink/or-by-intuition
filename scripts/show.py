#!/usr/bin/env python3
"""在终端打印书中的任意一张计算表：python3 scripts/show.py dijkstra

不带参数时列出全部可用名字。表里的数字当场由 scripts/orbook 重新算出。
"""
import re
import sys
import unicodedata
from tables import PLOTS, TABLES


def plain(x):
    s = str(x).replace('\\boldsymbol\\lambda', 'λ').replace('\\lambda', 'λ').replace('\\infty', '∞').replace('\\leftarrow', '←')
    s = re.sub(r'\\(?:textbf|mathrm|node)\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\(?:textbf|mathrm)\{([^{}]*)\}', r'\1', s)
    return s.replace('\\times', '×').replace('$', '').replace('\\{', '{').replace('\\}', '}').replace('\\%', '%').replace('\\', '')


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)


def show(name):
    if name in TABLES:
        _, header, f = TABLES[name]
    else:
        header, f = PLOTS[name]
    rows = [[plain(x) for x in r] if r else None for r in [header, None, *f()]]
    size = [max(width(r[i]) for r in rows if r) for i in range(len(header))]
    for r in rows:
        print('-' * (sum(size) + 2 * len(size)) if r is None
              else '  '.join(c + ' ' * (n - width(c)) for c, n in zip(r, size)))


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in {*TABLES, *PLOTS}:
        show(sys.argv[1])
    else:
        print('用法：python3 scripts/show.py <名字>\n表格：' + '、'.join(TABLES) + '\n曲线：' + '、'.join(PLOTS))
