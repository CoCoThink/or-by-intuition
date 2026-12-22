// 堆结构对比：同一套 Dijkstra，只换优先队列。
// 编译运行：g++ -O2 -std=c++17 scripts/heap_bench.cpp -o heap_bench && ./heap_bench
// 输出 CSV：图, 节点数, 弧数, 队列, 毫秒（5 次中位数）, 距离校验和
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <queue>
#include <random>
#include <string>
#include <vector>
using namespace std;
using ll = long long;
constexpr int INF = 1 << 30;

struct Graph { int n; vector<int> off, to, w; };

Graph build(int n, const vector<array<int, 3>>& es) {
  Graph g{n, vector<int>(n + 1), {}, {}};
  for (auto& e : es) { g.off[e[0] + 1]++; g.off[e[1] + 1]++; }
  for (int i = 0; i < n; i++) g.off[i + 1] += g.off[i];
  g.to.resize(es.size() * 2); g.w.resize(es.size() * 2);
  auto pos = g.off;
  for (auto& e : es) {
    g.to[pos[e[0]]] = e[1]; g.w[pos[e[0]]++] = e[2];
    g.to[pos[e[1]]] = e[0]; g.w[pos[e[1]]++] = e[2];
  }
  return g;
}
Graph grid(int side, int maxw, unsigned seed) {
  mt19937 r(seed); uniform_int_distribution<int> d(1, maxw); vector<array<int, 3>> es;
  for (int i = 0; i < side; i++) for (int j = 0; j < side; j++) {
    int u = i * side + j;
    if (j + 1 < side) es.push_back({u, u + 1, d(r)});
    if (i + 1 < side) es.push_back({u, u + side, d(r)});
  }
  return build(side * side, es);
}
// 随机稀疏图：搜索前沿很大，堆里常有几十万个元素。
Graph sparse(int n, int m, int maxw, unsigned seed) {
  mt19937 r(seed); uniform_int_distribution<int> v(0, n - 1), d(1, maxw); vector<array<int, 3>> es;
  for (int i = 1; i < n; i++) es.push_back({(int)(r() % i), i, d(r)});
  while ((int)es.size() < m) { int a = v(r), b = v(r); if (a != b) es.push_back({a, b, d(r)}); }
  return build(n, es);
}
// 稠密图上让 decrease-key 尽量多：直达边很贵，多走几步更便宜。
Graph dense(int n, unsigned seed) {
  mt19937 r(seed); uniform_int_distribution<int> d(0, 50); vector<array<int, 3>> es;
  for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++)
    es.push_back({i, j, 1 + (j - i) * 20 - min(19, d(r)) });
  return build(n, es);
}

template <int D> struct DHeap {            // d 叉堆，带位置表
  vector<int> key, pos; vector<pair<int, int>> a;
  explicit DHeap(int n) : pos(n, -1) { a.reserve(n); }
  bool empty() { return a.empty(); }
  void up(int i) { auto x = a[i]; while (i) { int p = (i - 1) / D; if (a[p].first <= x.first) break;
      a[i] = a[p]; pos[a[i].second] = i; i = p; } a[i] = x; pos[x.second] = i; }
  void push(int k, int v) { a.push_back({k, v}); up((int)a.size() - 1); }
  void decrease(int k, int v) { a[pos[v]].first = k; up(pos[v]); }
  pair<int, int> pop() { auto top = a[0], x = a.back(); a.pop_back(); int n = (int)a.size(), i = 0;
    if (n) { for (;;) { int c = i * D + 1; if (c >= n) break; int e = min(c + D, n), b = c;
        for (int j = c + 1; j < e; j++) if (a[j].first < a[b].first) b = j;
        if (x.first <= a[b].first) break; a[i] = a[b]; pos[a[i].second] = i; i = b; }
      a[i] = x; pos[x.second] = i; }
    return top; }
};
struct Lazy {                              // std::priority_queue + 惰性删除
  priority_queue<pair<int, int>, vector<pair<int, int>>, greater<>> q; vector<char> out;
  explicit Lazy(int n) : out(n) {}
  void skip() { while (!q.empty() && out[q.top().second]) q.pop(); }
  bool empty() { skip(); return q.empty(); }
  void push(int k, int v) { q.push({k, v}); }
  void decrease(int k, int v) { q.push({k, v}); }
  pair<int, int> pop() { skip(); auto t = q.top(); q.pop(); out[t.second] = 1; return t; }
};
struct Pairing {                           // 配对堆，孩子-兄弟表示
  vector<int> k, ch, nx, pv; int root = -1; vector<int> buf;
  explicit Pairing(int n) : k(n), ch(n, -1), nx(n, -1), pv(n, -1) {}
  bool empty() { return root < 0; }
  int link(int a, int b) { if (a < 0) return b; if (b < 0) return a; if (k[b] < k[a]) swap(a, b);
    nx[b] = ch[a]; if (ch[a] >= 0) pv[ch[a]] = b; pv[b] = a; ch[a] = b; return a; }
  void push(int key, int v) { k[v] = key; ch[v] = nx[v] = pv[v] = -1; root = link(root, v); }
  void decrease(int key, int v) { k[v] = key; if (v == root) return; int p = pv[v];
    if (ch[p] == v) ch[p] = nx[v]; else nx[p] = nx[v]; if (nx[v] >= 0) pv[nx[v]] = p;
    nx[v] = pv[v] = -1; root = link(root, v); }
  pair<int, int> pop() { int r = root; buf.clear();
    for (int c = ch[r]; c >= 0;) { int a = c, b = nx[a], n = b < 0 ? -1 : nx[b];
      nx[a] = pv[a] = -1; if (b >= 0) nx[b] = pv[b] = -1; buf.push_back(link(a, b)); c = n; }
    root = -1; for (int i = (int)buf.size() - 1; i >= 0; i--) root = link(root, buf[i]);
    return {k[r], r}; }
};
struct Fib {                               // 斐波那契堆
  vector<int> k, ch, l, r, p, deg; vector<char> mark; int mn = -1; vector<int> slot, roots;
  explicit Fib(int n) : k(n), ch(n, -1), l(n), r(n), p(n, -1), deg(n), mark(n), slot(64, -1) {}
  bool empty() { return mn < 0; }
  void ins(int v) { p[v] = -1; if (mn < 0) { l[v] = r[v] = v; mn = v; return; }
    l[v] = mn; r[v] = r[mn]; l[r[mn]] = v; r[mn] = v; if (k[v] < k[mn]) mn = v; }
  void push(int key, int v) { k[v] = key; ch[v] = -1; deg[v] = 0; mark[v] = 0; ins(v); }
  void cut(int v) { int q = p[v]; if (r[v] == v) ch[q] = -1; else { l[r[v]] = l[v]; r[l[v]] = r[v];
      if (ch[q] == v) ch[q] = r[v]; } deg[q]--; mark[v] = 0; ins(v); }
  void decrease(int key, int v) { k[v] = key; int q = p[v]; if (q >= 0 && key < k[q]) { cut(v);
      while (p[q] >= 0) { if (!mark[q]) { mark[q] = 1; break; } int z = p[q]; cut(q); q = z; } }
    if (key < k[mn]) mn = v; }
  pair<int, int> pop() { int z = mn; roots.clear();
    for (int x = r[z]; x != z; x = r[x]) roots.push_back(x);
    if (ch[z] >= 0) { int c = ch[z], x = c; do { roots.push_back(x); x = r[x]; } while (x != c); }
    int top = -1;
    for (int x : roots) { p[x] = -1; int d = deg[x]; while (slot[d] >= 0) { int y = slot[d]; slot[d] = -1;
        if (k[y] < k[x]) swap(x, y); p[y] = x; mark[y] = 0;
        if (ch[x] < 0) { ch[x] = y; l[y] = r[y] = y; } else { int c = ch[x]; l[y] = c; r[y] = r[c]; l[r[c]] = y; r[c] = y; }
        d = ++deg[x]; } slot[d] = x; top = max(top, d); }
    mn = -1; for (int d = 0; d <= top; d++) if (slot[d] >= 0) { ins(slot[d]); slot[d] = -1; }
    return {k[z], z}; }
};
struct Bucket {                            // Dial 桶队列（循环桶 + 惰性删除）
  vector<vector<int>> b; vector<int> k; vector<char> out; int cur = 0; ll cnt = 0; size_t m;
  Bucket(int n, int maxw) : b(maxw + 1), k(n), out(n), m(maxw + 1) {}
  bool empty() { return cnt == 0; }
  void push(int key, int v) { k[v] = key; b[key % m].push_back(v); cnt++; }
  void decrease(int key, int v) { k[v] = key; b[key % m].push_back(v); }
  pair<int, int> pop() { for (;;) { auto& q = b[cur % m]; while (!q.empty()) { int v = q.back(); q.pop_back();
        if (!out[v] && k[v] == cur) { out[v] = 1; cnt--; return {cur, v}; } } cur++; } }
};

template <class Q> ll dijkstra(const Graph& g, Q& q, ll* dec) {
  vector<int> dist(g.n, INF); vector<char> done(g.n); dist[0] = 0; q.push(0, 0);
  while (!q.empty()) { auto [d, u] = q.pop(); done[u] = 1;
    for (int e = g.off[u]; e < g.off[u + 1]; e++) { int v = g.to[e]; if (done[v]) continue; int nd = d + g.w[e];
      if (dist[v] == INF) { dist[v] = nd; q.push(nd, v); }
      else if (nd < dist[v]) { dist[v] = nd; q.decrease(nd, v); if (dec) ++*dec; } } }
  ll s = 0; for (int x : dist) s += x; return s;
}
template <class F> void bench(const string& gname, const Graph& g, const string& qname, F make) {
  vector<double> t; ll sum = 0, dec = 0;
  for (int rep = 0; rep < 5; rep++) { auto a = chrono::steady_clock::now(); auto q = make(); dec = 0;
    sum = dijkstra(g, q, &dec);
    t.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - a).count()); }
  sort(t.begin(), t.end());
  printf("%s,%d,%zu,%s,%.1f,%lld,%lld\n", gname.c_str(), g.n, g.to.size(), qname.c_str(), t[2], dec, sum);
  fflush(stdout);
}
void all(const string& name, const Graph& g, int maxw) {
  bench(name, g, "binary", [&] { return DHeap<2>(g.n); });
  bench(name, g, "4-ary", [&] { return DHeap<4>(g.n); });
  bench(name, g, "8-ary", [&] { return DHeap<8>(g.n); });
  bench(name, g, "lazy", [&] { return Lazy(g.n); });
  bench(name, g, "pairing", [&] { return Pairing(g.n); });
  bench(name, g, "fibonacci", [&] { return Fib(g.n); });
  bench(name, g, "bucket", [&] { return Bucket(g.n, maxw); });
}
int main() {
  printf("graph,n,arcs,queue,ms,decrease,checksum\n");
  all("grid", grid(1000, 100, 1), 100);
  all("sparse", sparse(500000, 2000000, 1000, 1), 1000);
  { auto g = dense(3000, 1); all("dense", g, *max_element(g.w.begin(), g.w.end())); }
}
