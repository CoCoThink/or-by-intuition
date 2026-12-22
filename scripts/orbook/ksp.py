"""K 短简单路：Yen 算法。"""
from __future__ import annotations
from heapq import heappush, heappop
from .graph import length
from .shortest import shortest


# [yen]
def yen(adj, s, t, K):
    first = shortest(adj, s, t)[1]
    if first is None:
        return []
    found, heap, seen = [first], [], {first}
    while len(found) < K:
        last = found[-1]
        for i in range(len(last) - 1):       # 在第 i 个节点处岔开
            root = last[:i + 1]
            banned = {p[i + 1] for p in found if len(p) > i + 1 and p[:i + 1] == root}
            sub = {u: {v: w for v, w in nbrs.items()
                       if v not in root[:-1] and not (u == root[-1] and v in banned)}
                   for u, nbrs in adj.items() if u not in root[:-1]}
            _, spur = shortest(sub, root[-1], t)
            if spur:
                path = root[:-1] + spur
                if path not in seen:
                    seen.add(path)
                    heappush(heap, (length(adj, path), path))
        if not heap:
            break
        found.append(heappop(heap)[1])
    return found
# [/yen]


def yen_trace(adj, s, t, K):
    """记录每一轮在哪个节点岔开、禁用哪些下一跳、得到哪条候选。"""
    found, heap, seen, rows = [shortest(adj, s, t)[1]], [], set(), []
    seen.add(found[0])
    while len(found) < K:
        last = found[-1]
        for i in range(len(last) - 1):
            root = last[:i + 1]
            banned = {p[i + 1] for p in found if len(p) > i + 1 and p[:i + 1] == root}
            sub = {u: {v: w for v, w in n.items() if v not in root[:-1]
                       and not (u == root[-1] and v in banned)}
                   for u, n in adj.items() if u not in root[:-1]}
            _, spur = shortest(sub, root[-1], t)
            path = root[:-1] + spur if spur else None
            fresh = path is not None and path not in seen
            if fresh:
                seen.add(path)
                heappush(heap, (length(adj, path), path))
            rows.append((len(found) + 1, root, sorted(banned), path, fresh))
        if not heap:
            break
        found.append(heappop(heap)[1])
    return found, rows
