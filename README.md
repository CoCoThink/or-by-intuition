# OR by Intuition · 从一条最短路，到一张光网络

> **先有问题，再有直觉，然后才有公式。**

一本中文运筹算法教程，讲精确算法，也讲启发式算法。全书围绕一个问题展开：六座城市、八条光缆、六条业务，每条业务各走各的最短路，网就堵了。怎样选路、选波长，又怎样知道自己的方案离最好还有多远？

同一张六城网从第一页用到最后一页。每个算法先在它上面手算一遍，再放大到 14 个节点、一百条业务的网络上检验。

## 写给谁，读完能做什么

写给要解决选路、排序、分配这类问题的工程师和学生。会读简单的 Python，知道什么是图、什么是不等式，就可以开始，不要求学过运筹学。

读完可以：把实际问题写成变量、约束和目标；实现 Dijkstra、A*、K 短路、分离最短路、多标签、Bellman–Held–Karp、拉格朗日松弛和列生成；设计邻域搜索、禁忌搜索和 ALNS，并用下界说明结果有多好；比较光网络选路的 KSP 与分层图两条技术路线。

## 全书结构

章号由 LaTeX 自动生成，以 [book/main.tex](book/main.tex) 为准。

| 部分 | 内容 | 回答的问题 |
|---|---|---|
| 序章 | 六条业务，两个波长 | 为什么各走最短路会堵，怎样证明 53 最优？ |
| 一 · 把问题写下来 | 变量与约束、线性规划与对偶、分支定界 | 界从哪里来？ |
| 二 · 最短路 | Dijkstra、堆优化、堆的效率对比、A*、K 短路 | 一次搜索能有多快？ |
| 三 · 精确算法 | 分离最短路及示例、多标签、BHK 及流程、拉格朗日松弛、投影对偶上升 | 加了约束，怎样仍然精确，或给出可靠的界？ |
| 四 · 启发式 | 邻域搜索、禁忌搜索、ALNS、多目标优化 | 没有证明时，怎样找到好解？ |
| 五 · 光网络 | RWA／RSA、列生成、KSP 路线、分层图路线、再生器共用与端口优化、怎样选 | 全部合起来，用在真实规模上如何？ |

附录依次是数据与速查、代码与复算、练习、解答、术语表、来源。

**关于分层图路线：** 书中把它写成“一个内核加若干外围工具”：内核在分层图上搜索，对一条业务、在当前占用下精确，支持长度上限、再生、必经和主备分离；全网的问题交给 ALNS、列生成等方法。内核用到的方法都有公开文献，见附录“来源与说明”；怎样组合是本书的安排。

## 运行代码

需要 Python 3.12 以上。

```bash
python3 -m pip install -r requirements-book.txt
```

```bash
python3 scripts/show.py layered
```

第二条命令打印第五部分的搜索过程；不带参数则列出书中全部表名。换成自己的网络，只需改 [scripts/orbook/network.py](scripts/orbook/network.py)。

## 构建 PDF

```bash
bash scripts/build_book.sh
```

产物为 `book/build/main.pdf`。环境要求和检查命令见[编写与维护指南](CONTRIBUTING.md)。

## 数字从哪里来

- 书中的表、曲线和代码框由 [scripts/tables.py](scripts/tables.py) 与算法库生成，不手工抄写。
- 正文里的关键数字带有核对表达式，由 [scripts/check_teaching_claims.py](scripts/check_teaching_claims.py) 重新计算并比对。
- 每个精确算法都在随机小图上与穷举或整数规划对照，见 [scripts/check_algorithms.py](scripts/check_algorithms.py)。
- 放大实验使用固定随机种子，记录在 [book/data/experiments.json](book/data/experiments.json)。只有堆的计时与机器有关。

## 参考与许可

结构和版式参考了 [AI by Intuition](https://github.com/CoCoThink/ai-by-intuition)（CoCoThink and contributors，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），内容重新编写，样式宏有改动。各章方法的原始文献见附录“来源与说明”。

本仓库自身的许可证尚未选定。公开发布前请补上 LICENSE，并保留上面这段署名。
