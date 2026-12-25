# 编写与维护指南

写作、排版、生成、检查的规则都在这里，其他文档只链接，不重复。

## 源码导览

| 路径 | 内容 |
|---|---|
| [book/main.tex](book/main.tex) | 唯一整书入口，章节次序只在这里决定 |
| [book/preamble.tex](book/preamble.tex) | 字体、颜色、全部宏和环境 |
| [book/part-maps.tex](book/part-maps.tex) | 各部分的开篇问题、学习目标、地图和收尾 |
| `book/chapters/NN-slug.tex` | 一章一个文件；`slug` 同时是标签 `ch:slug` 和练习文件名 |
| `book/exercises/slug.tex` | 自测、练习、提示、解答的唯一来源 |
| `book/generated/` | 生成的表、曲线和代码框，**不要手改** |
| `book/data/` | 放大实验和计时的记录 |
| `scripts/orbook/` | 算法库，也是代码框的来源 |
| [scripts/tables.py](scripts/tables.py) | 每张表、每条曲线一个函数 |

## 写作原则

1. **先问题，再直觉，后公式。** 标题直接说出问题或结论；每章开头用一个具体困难引出方法。
2. **先在六城网上手算。** 新方法先给出能用笔复算的例子，再讲一般情形，最后放大。
3. **每个启发式都要配一个界或精确解。** 只说“效果不错”不算结论。
4. **说清适用条件。** 贪心、支配、下界各自依赖什么假设，写在正文里。
5. 句子短，少用形容词。术语第一次出现时用 `\term{键}{词}` 标出，并在附录术语表加一行。
6. **推导不跳步。** 公式出现之前，先说它要算什么、每个量是什么单位；出现之后，代一组数进去。每一步只做一件事，读者不动笔就能看出上一行怎样变成下一行。
7. **数学工具当场讲。** 概率、导数、矩阵这类工具，第一次用到时用眼前的例子讲清，并在附录 A 的“数学小抄”加一行。不要让读者先去查别的书。
8. **章与章接得上。** 从第二章起，开头用 `\recap{…}` 复述本章要用到的旧结论，只引前面的章，并且说出结论本身，不能只写章名。结尾用一两句话说明还剩什么问题，下一章怎样接着讲；每部分的最后一章由 `\partexit` 承接。
9. 不写死章号和部分号，用 `\chapref{slug}` 和 `\partref{名字}`；部分的名字是 [book/part-maps.tex](book/part-maps.tex) 里 `\partentry` 的第一个参数。

## 数字与生成文件

正文出现计算得到的关键数字时，在旁边加一行核对表达式：

```latex
%@ f"长 {spl('A','F')}"
从 A 到 F 最短，长 12。
```

表达式返回的字符串必须原样出现在附近（前 6 行、后 14 行）的正文里。可用的名字见 [scripts/check_teaching_claims.py](scripts/check_teaching_claims.py) 开头。

增加一张表：在 [scripts/tables.py](scripts/tables.py) 写一个带 `@table('名字', 列格式, 表头)` 的函数，正文用 `\input{generated/tab-名字}`，然后重新生成：

```bash
python3 scripts/build_generated.py
```

增加一段代码：在算法库里用 `# [名字]` 和 `# [/名字]` 包住，正文用 `\codefile{名字}{标题}`。单行不超过 92 个半角字符，汉字按两个计；`check_book_contract.py` 会检查。

改动 [scripts/orbook/network.py](scripts/orbook/network.py) 或会影响放大实验的算法后，重跑实验（约半分钟）：

```bash
python3 scripts/run_experiments.py
```

“再生器与端口”一章里求解器的限时结果单独记录，与机器快慢有关（约一分钟）：

```bash
python3 scripts/port_solver.py
```

堆的计时单独运行，结果与机器有关，更新时同时改“堆的效率对比”一章里注明的机器型号：

```bash
g++ -O2 -std=c++17 scripts/heap_bench.cpp -o heap_bench && ./heap_bench > book/data/heap-bench.csv
```

## 练习

练习文件只用两个命令：`\selfcheck{题}{答}` 和 `\exercise{基础|标准|挑战}{题}{提示}{答}`。同一个文件会被读三次：章末只印自测题，附录 C 印练习和提示，附录 D 印解答。解答里的数字同样可以加核对表达式，写在命令之后另起一行。

## 环境与构建

- Python 3.12 以上，依赖见 [requirements-book.txt](requirements-book.txt)。
- TeX Live 2026，含 LuaLaTeX、latexmk、ctex、tcolorbox、pgfplots。
- 字体：Noto Serif、Noto Sans、Noto Sans Mono、Noto Serif CJK SC、Noto Sans CJK SC、Noto Sans Symbols2。Debian／Ubuntu 安装 `fonts-noto-core fonts-noto-mono fonts-noto-cjk`。

```bash
bash scripts/build_book.sh
```

`PYTHON` 环境变量指定解释器，`BOOK_BUILD_DIR` 指定输出目录。

## 提交前检查

```bash
bash scripts/check_all.sh
```

| 检查 | 能发现什么 |
|---|---|
| `check_book_contract.py` | 缺文件、缺标签、悬空引用、练习或术语表不同步、写死的章号或部分号、缺少“接着用”或引用了后面的章 |
| `build_generated.py --check` | 生成文件过期 |
| `check_teaching_claims.py` | 正文数字与计算结果不符 |
| `check_algorithms.py` | 算法在随机小图上与穷举不一致 |
| `run_experiments.py --check` | 放大实验无法复现 |

构建后再查看日志中的 Overfull、Missing character 和 undefined，并翻看受影响的页面。脚本查不出图上的文字遮挡，这一步要用眼睛。

## 已知的取舍

- PDF 没有做 PDF/UA 无障碍标签。图的替代文字已写在 `bookfigure` 的第三个参数里，以后需要时可以接上。
- 代码以好懂为先，用于生产前请重写热点。
