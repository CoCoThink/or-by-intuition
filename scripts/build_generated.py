#!/usr/bin/env python3
"""由算法代码生成书中的表格、曲线、代码清单与六城网图形宏。

python3 scripts/build_generated.py            # 写入 book/generated/
python3 scripts/build_generated.py --check    # 只比对，不写入；不一致则失败
"""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import sys
from orbook.network import COORD, COST, LENGTH
from tables import PLOTS, QUEUE, TABLES, bench

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'book/generated'
NOTE = '% 由 scripts/build_generated.py 生成，请改 scripts/ 下的来源。\n'
WRAP = {'tabu', 'dual', 'labels', 'layered', 'lazy-heap', 'larac', 'three-plans', 'swap', 'residual-bf', 'regen-options', 'flows'}   # 列多的表用小一号字


def tabular(name):
    spec, header, f = TABLES[name]
    assert len(spec) == len(header), (name, spec, header)
    lines = [' & '.join(map(str, header)) + r'\\\midrule']
    for r in f():
        if r is None:
            lines.append(r'\midrule')
        else:
            assert len(r) == len(header), (name, r)
            lines.append(' & '.join(map(str, r)) + r'\\')
    size = r'\footnotesize' if name in WRAP else ''
    return (NOTE + f'{{{size}\\setlength{{\\tabcolsep}}{{{"4pt" if name in WRAP else "6pt"}}}'
            + f'\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}}\n')


def dat(name):
    header, f = PLOTS[name]
    return '\n'.join([' '.join(header)] + [' '.join(f'{x:.6g}' for x in r) for r in f()]) + '\n'


def network():
    coord = '\n'.join(f'\\coordinate ({v}) at ({x},{y});' for v, (x, y) in COORD.items())
    nodes = '\n'.join(f'\\node[city] at ({v}) {{{v}}};' for v in COORD)
    fibers = '\n'.join(f'\\draw[fiber] ({u})--({v});' for u, v in LENGTH)
    pos = {('B', 'E'): .27, ('C', 'D'): .27}            # 两条交叉的边，标签错开
    lab = lambda t: '\n'.join(f'\\path ({u})--({v}) node[weight,pos={pos.get((u, v), .5)}] {{{t[u, v]}}};' for u, v in LENGTH)
    both = {e: f'{LENGTH[e]}\\,/\\,{COST[e]}' for e in LENGTH}
    return (NOTE + f'\\newcommand{{\\netcoords}}{{%\n{coord}}}\n\\newcommand{{\\netfibers}}{{%\n{fibers}}}\n'
            f'\\newcommand{{\\netlengths}}{{%\n{lab(LENGTH)}}}\n\\newcommand{{\\netboth}}{{%\n{lab(both)}}}\n'
            f'\\newcommand{{\\netnodes}}{{%\n{nodes}}}\n')


def heap_ratio():
    """堆耗时与二叉堆之比，供柱状图使用；计时数据来自 book/data/heap-bench.csv。"""
    out = []
    for g in ('grid', 'sparse', 'dense'):
        ms = bench(g)
        pts = ' '.join(f'({QUEUE[q]},{ms[q] / ms["binary"]:.3f})' for q in ms if q != 'binary')
        out.append(f'\\expandafter\\def\\csname heapratio@{g}\\endcsname{{{pts}}}')
    return NOTE + '\\newcommand{\\heapratio}[1]{\\csname heapratio@#1\\endcsname}\n' + '\n'.join(out) + '\n'


def code_regions():
    """抽取 # [名字] 与 # [/名字] 之间的代码；多余的说明用空行去掉。"""
    out = {}
    for path in sorted((ROOT / 'scripts/orbook').glob('*.py')):
        text = path.read_text()
        for tag, body in re.findall(r'^# \[(\w+)\]\n(.*?)^# \[/\1\]$', text, re.S | re.M):
            assert tag not in out, tag
            out[tag] = re.sub(r'\n{3,}', '\n\n', body).strip('\n') + '\n'
    return out


def build():
    files = {'network.tex': network(), 'heap-ratio.tex': heap_ratio()}
    files.update({f'tab-{n}.tex': tabular(n) for n in TABLES})
    files.update({f'plot-{n}.dat': dat(n) for n in PLOTS})
    files.update({f'code/{n}.txt': t for n, t in code_regions().items()})
    return files


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    check = ap.parse_args().check
    files, stale = build(), []
    for name, text in files.items():
        path = OUT / name
        if not path.exists() or path.read_text() != text:
            stale.append(name)
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    extra = [str(q.relative_to(OUT)) for q in OUT.rglob('*') if q.is_file() and str(q.relative_to(OUT)) not in files]
    if check and (stale or extra):
        sys.exit(f'生成文件已过时：{stale + extra}；请重新生成；不再需要的文件请手工删除')
    print(f'生成文件 {len(files)} 个，' + ('全部一致' if check else f'更新 {len(stale)} 个')
          + (f'；多余文件 {extra}' if extra else ''))
