"""五种优先队列的教学实现，统一接口：push / pop / decrease，并统计操作次数。"""
from __future__ import annotations
from heapq import heappush, heappop


# [dheap]
class DHeap:
    """d 叉堆；pos 记录每个元素的下标，使 decrease 能定位。"""
    def __init__(self, d=2):
        self.d, self.a, self.pos = d, [], {}
        self.compares = self.moves = 0

    def _put(self, i, pair):
        self.a[i], self.pos[pair[1]] = pair, i
        self.moves += 1

    def _up(self, i):
        x = self.a[i]
        while i:
            p = (i - 1) // self.d
            self.compares += 1
            if self.a[p] <= x:
                break
            self._put(i, self.a[p])          # 父节点下移，空位上移
            i = p
        self._put(i, x)

    def _down(self, i):
        x, n = self.a[i], len(self.a)
        while (first := self.d * i + 1) < n:
            kids = range(first, min(first + self.d, n))
            self.compares += len(kids)       # 选最小孩子，再与 x 比
            c = min(kids, key=self.a.__getitem__)
            if x <= self.a[c]:
                break
            self._put(i, self.a[c])
            i = c
        self._put(i, x)

    def push(self, key, item):
        self.a.append((key, item))
        self._up(len(self.a) - 1)

    def decrease(self, key, item):
        i = self.pos[item]
        self.a[i] = (key, item)
        self._up(i)

    def pop(self):
        top, last = self.a[0], self.a.pop()
        if self.a:
            self.a[0] = last
            self._down(0)
        del self.pos[top[1]]
        return top

    def __len__(self):
        return len(self.a)
# [/dheap]


class LazyHeap:
    """heapq + 惰性删除：decrease 直接再压一条，pop 时跳过旧记录。"""
    def __init__(self):
        self.a, self.key, self.stale, self.peak = [], {}, 0, 0

    def push(self, key, item):
        self.key[item] = key
        heappush(self.a, (key, item))
        self.peak = max(self.peak, len(self.a))

    decrease = push

    def pop(self):
        while True:
            key, item = heappop(self.a)
            if self.key.get(item) == key:
                del self.key[item]
                return key, item
            self.stale += 1

    def __len__(self):
        return len(self.key)


# [pairing]
class PairingHeap:
    """配对堆：节点 = [键, 元素, 孩子列表, 父节点]。"""
    def __init__(self):
        self.root, self.node, self.compares, self.moves = None, {}, 0, 0

    def _link(self, a, b):
        if a is None or b is None:
            return a or b
        self.compares += 1
        self.moves += 1
        if b[:2] < a[:2]:
            a, b = b, a
        a[2].append(b)                       # 键大的挂到键小的下面
        b[3] = a
        return a

    def push(self, key, item):
        self.node[item] = [key, item, [], None]
        self.root = self._link(self.root, self.node[item])

    def decrease(self, key, item):
        x = self.node[item]
        x[0] = key
        if x is not self.root:               # 剪下来，再与根配对
            x[3][2].remove(x)
            x[3] = None
            self.root = self._link(self.root, x)

    def pop(self):
        key, item, kids, _ = self.root
        for k in kids:
            k[3] = None
        pairs = [self._link(*kids[i:i + 2]) if i + 1 < len(kids) else kids[i]
                 for i in range(0, len(kids), 2)]
        root = None
        for p in reversed(pairs):            # 第二趟从右往左合并
            root = self._link(root, p)
        self.root = root
        del self.node[item]
        return key, item

    def __len__(self):
        return len(self.node)
# [/pairing]


# [bucket]
class BucketQueue:
    """Dial 桶队列：键为非负整数，且出队的键单调不减。"""
    def __init__(self, span):
        self.b, self.key = [set() for _ in range(span + 1)], {}
        self.cur, self.scans, self.moves = 0, 0, 0

    def push(self, key, item):
        self.key[item] = key
        self.b[key % len(self.b)].add(item)  # 循环使用 C+1 个桶
        self.moves += 1

    def decrease(self, key, item):
        self.b[self.key[item] % len(self.b)].remove(item)
        self.push(key, item)

    def pop(self):
        while not self.b[self.cur % len(self.b)]:
            self.cur += 1
            self.scans += 1
        item = self.b[self.cur % len(self.b)].pop()
        return self.key.pop(item), item

    def __len__(self):
        return len(self.key)
# [/bucket]


def dijkstra_with(queue, adj, s):
    """同一套 Dijkstra，换不同的队列；返回距离与 (push, decrease, pop) 次数。"""
    dist, done = {s: 0}, set()
    ops = [1, 0, 0]
    queue.push(0, s)
    while len(queue):
        d, u = queue.pop()
        ops[2] += 1
        done.add(u)
        for v, w in adj[u].items():
            if v in done:
                continue
            if v not in dist:
                dist[v] = d + w
                queue.push(d + w, v)
                ops[0] += 1
            elif d + w < dist[v]:
                dist[v] = d + w
                queue.decrease(d + w, v)
                ops[1] += 1
    return dist, tuple(ops)
