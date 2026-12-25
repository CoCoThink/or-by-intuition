#!/usr/bin/env python3
"""检查书的结构约定：章节、标签、引用、练习、术语、代码区域和生成文件是否对得上。

只看源码，不编译，一秒内完成。约定的说明见 CONTRIBUTING.md。
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import sys
from unicodedata import east_asian_width

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / 'book'
errors: list[str] = []


def need(ok, message):
    if not ok:
        errors.append(message)


def body(path):
    """去掉注释行，保留其余内容。"""
    return '\n'.join(x for x in path.read_text().splitlines() if not x.lstrip().startswith('%'))


def argument(t, macro):
    """宏 \\macro{……} 的参数，花括号可以嵌套；没有这个宏时返回空串。"""
    start = t.find(f'\\{macro}{{')
    if start < 0:
        return ''
    start = i = start + len(macro) + 2
    depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(t[i], 0)
        i += 1
    return t[start:i - 1]


main = body(BOOK / 'main.tex')
order = re.findall(r'\\input\{chapters/([^}]+)\}', main)
files = {p.stem: p for p in (BOOK / 'chapters').glob('*.tex')}
chapters = [n for n in order if re.match(r'\d\d-', n) and not n.startswith('00-')]
slugs = [n[3:] for n in chapters]
text = {n: body(p) for n, p in files.items()}
exercises = {p.stem: body(p) for p in (BOOK / 'exercises').glob('*.tex')}
parts = body(BOOK / 'part-maps.tex')
everything = '\n'.join([*text.values(), *exercises.values(), parts])

# 1. main.tex 与目录一一对应，文件编号连续
need(sorted(order) == sorted(files), f'main.tex 与 chapters/ 不一致：{sorted(set(order) ^ set(files))}')
need([int(n[:2]) for n in chapters] == list(range(1, len(chapters) + 1)), '章文件编号不连续或次序不对')

# 2. 每章：章首线、唯一标题、标签、章末自测
for name, slug in zip(chapters, slugs):
    t = text[name]
    need(t.startswith('\\chapterrule'), f'{name}：开头应为 \\chapterrule')
    need(len(re.findall(r'\\section\{', t)) == 1, f'{name}：应当只有一个 \\section')
    need(f'\\label{{ch:{slug}}}' in t, f'{name}：缺少标签 ch:{slug}')
    need(t.count('\\chapterchecks{') == 1 and f'\\chapterchecks{{{slug}}}' in t, f'{name}：应有且只有一个 \\chapterchecks{{{slug}}}')
    need(f'\\mapchapter{{{slug}}}' in parts, f'part-maps.tex：地图里没有 {slug}')
    # “接着用”复述本章要用到的旧结论：第 1 章不需要，其余各章恰好一段，而且只能引前面的章
    count = t.count('\\recap{')
    need(count == (slug != slugs[0]), f'{name}：“接着用”有 {count} 段，除第 1 章外应当恰好一段')
    back = re.findall(r'\\chapref\{([^}]+)\}', argument(t, 'recap'))
    need(back or slug == slugs[0], f'{name}：“接着用”没有说明结论出自哪一章')
    late = [s for s in back if s in slugs[slugs.index(slug):]]
    need(not late, f'{name}：“接着用”引用了还没读到的章 {late}')
for name, t in {**text, **{f'exercises/{k}': v for k, v in exercises.items()}, 'part-maps': parts}.items():
    need(re.search(r'第\s*\d+\s*章', t) is None, f'{name}：写死了章号，请用 \\chapref')
    need(re.search(r'第[一二三四五六七八九十]+部分', t) is None, f'{name}：写死了部分号，请用 \\partref')

# 3. 练习：每章一个文件，附录 C、D 都列出，至少两道自测、两道练习
want = {'prologue', *slugs}
need(set(exercises) == want, f'练习文件与章不一致：{sorted(set(exercises) ^ want)}')
for slug, t in exercises.items():
    need(t.count('\\selfcheck{') >= 2 and t.count('\\exercise{') >= 2, f'exercises/{slug}：题目太少')
    levels = re.findall(r'\\exercise\{([^}]*)\}', t)
    need(set(levels) <= {'基础', '标准', '挑战'}, f'exercises/{slug}：难度只能是基础、标准、挑战')
for name, macro in [('appendix-c-exercises', 'listbank'), ('appendix-d-solutions', 'listanswers')]:
    listed = re.findall(rf'\\{macro}\{{([^}}]+)\}}', text[name])
    need(listed == ['prologue', *slugs], f'{name}：列出的章与 main.tex 的次序不同')

# 4. 标签唯一，引用都有着落
labels = Counter(re.findall(r'\\label\{([^}#]+)\}', everything))
labels.update(f'term:{k}' for k in re.findall(r'\\term\{([^}]+)\}', everything))
labels.update(re.findall(r'\\begin\{bookfigure\}\{([^}]+)\}', everything))
labels.update(f'part:{k}' for k in re.findall(r'\\partentry\{([^}]+)\}', parts))
need(all(v == 1 for v in labels.values()), f'重复的标签：{[k for k, v in labels.items() if v > 1]}')
used = set(re.findall(r'\\(?:eq|page|name)?ref\*?\{([^}#]+)\}', everything))
used |= {f'ch:{s}' for s in re.findall(r'\\(?:chapref|mapchapter)\{([^}]+)\}', everything)}
used |= {f'part:{s}' for s in re.findall(r'\\partref\{([^}]+)\}', everything)}
need(used <= set(labels), f'引用了不存在的标签：{sorted(used - set(labels))}')
for fig in (k for k in labels if k.startswith('fig:')):
    need(len(re.findall(rf'\\begin\{{bookfigure\}}\{{{fig}\}}', everything)) == 1, f'{fig}：图应使用 bookfigure')

# 5. 术语：正文定义的都进术语表，反之亦然
terms = set(re.findall(r'\\term\{([^}]+)\}', everything))
listed = set(re.findall(r'\\gl\{([^}#]+)\}', text['appendix-e-glossary']))
need(terms == listed, f'术语表与正文不一致：{sorted(terms ^ listed)}')

# 6. 代码框与表格：区域存在，生成文件存在，没有无人使用的
regions = {m for p in (ROOT / 'scripts/orbook').glob('*.py') for m in re.findall(r'^# \[(\w+)\]$', p.read_text(), re.M)}
shown = set(re.findall(r'\\codefile\{([^}]+)\}', everything))
need(shown <= regions, f'代码区域不存在：{sorted(shown - regions)}')
need(regions <= shown, f'标记了却没有印在书里的代码区域：{sorted(regions - shown)}')
for p in sorted((BOOK / 'generated/code').glob('*.txt')):
    for i, line in enumerate(p.read_text().splitlines(), 1):
        width = sum(2 if east_asian_width(c) in 'WF' else 1 for c in line)      # 汉字占两格
        need(width <= 92, f'{p.name} 第 {i} 行宽 {width}，超过 92 个半角字符，会印出边界')
inputs = set(re.findall(r'\\input\{(generated/[^}]+)\}', everything))
inputs |= {m[:-4] if m.endswith('.tex') else m for m in re.findall(r'\{(generated/plot-[^}]+)\}', everything)}
for name in inputs:
    need((BOOK / name).exists() or (BOOK / f'{name}.tex').exists(), f'生成文件不存在：{name}')
tables = {p.stem for p in (BOOK / 'generated').glob('tab-*.tex')}
need(tables <= {n.split('/')[1] for n in inputs}, f'生成了却没有使用的表：{sorted(tables - {n.split("/")[1] for n in inputs})}')
for name in re.findall(r'\\rerun\{([^}]+)\}', everything):
    need(f'tab-{name}' in tables, f'\\rerun 指向不存在的表：{name}')

# 7. 仓库文档里的相对链接都存在
for doc in ('README.md', 'CONTRIBUTING.md', 'AGENTS.md'):
    p = ROOT / doc
    need(p.exists(), f'缺少 {doc}')
    for link in re.findall(r'\]\((?!https?:|#)([^)#]+)', p.read_text()) if p.exists() else []:
        need((ROOT / link).exists(), f'{doc}：链接失效 {link}')

if errors:
    print('\n'.join(errors))
    sys.exit(f'{len(errors)} 处不符合约定')
print(f'结构检查通过：{len(chapters)} 章，{len(labels)} 个标签，{len(terms)} 个术语，'
      f'{sum(t.count(chr(92) + "exercise{") for t in exercises.values())} 道练习，{len(shown)} 段代码，{len(tables)} 张表')
