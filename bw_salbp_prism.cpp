// BW-SALBP-PRISM: Clean-Room Native C++20/OpenMP Solver for the Simple Assembly Line
// Balancing Problem Type 1 (SALBP-1: Minimize Workstations m Subject to Cycle Time C
// and Precedence DAG G = (V, E)).
//
// Core Mathematical Innovations:
//   1. Exact Blind Lower Bounds LB1 (Capacity), LB2 (Half-Cycle), LB3 (Third-Cycle),
//      and Bidirectional LB4 (Exact Preemptive Jackson Schedule 1 | r_j, q_j, pmtn | C_max).
//   2. Compact 320-Bit Bitset Engine (5 x uint64_t, handles up to n = 320 tasks in O(1)
//      bitwise operations!) with Exact Transitive Closure, Extended Jackson Dominance,
//      and Zobrist-Hashed State-Memory Dominance Table (Branch, Bound, and Remember).
//   3. Bidirectional Modified Hoffmann Station-Packing (MHH) + Multi-Weight Beam-Hoffmann
//      + Exact Station-Oriented Branch-Bound-and-Remember (BBR) across Cooperative OpenMP
//      Islands (Forward Exact BBR, Reverse Exact BBR, and Diversified MHH-Beam Islands).
//
// Zero external libraries. Strictly blind CLI (reads ONLY n, C, m_edges, task times, edges).
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_salbp_prism.cpp -o bw_salbp_prism

// Guard against MinGW-w64 / libwinpthread 16-byte worker-thread stack alignment vs AVX 32-byte vmovdqa spills (GCC PR54412)
#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("no-avx")
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace salbp {

static constexpr int MAX_N = 320;
static constexpr int WORDS = 5; // 5 * 64 = 320 bits

struct Bitset {
    std::array<uint64_t, WORDS> w{};

    inline void clear() { w.fill(0ULL); }
    inline void set(int i) { w[size_t(i >> 6)] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[size_t(i >> 6)] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[size_t(i >> 6)] >> (i & 63)) & 1ULL; }
    inline bool empty() const { return (w[0] | w[1] | w[2] | w[3] | w[4]) == 0ULL; }
    inline bool operator==(const Bitset& o) const { return w == o.w; }

    inline bool is_subset_of(const Bitset& o) const {
        for (int k = 0; k < WORDS; ++k) if ((w[size_t(k)] & ~o.w[size_t(k)]) != 0ULL) return false;
        return true;
    }
    inline bool disjoint(const Bitset& o) const {
        for (int k = 0; k < WORDS; ++k) if ((w[size_t(k)] & o.w[size_t(k)]) != 0ULL) return false;
        return true;
    }
    inline void or_with(const Bitset& o) {
        for (int k = 0; k < WORDS; ++k) w[size_t(k)] |= o.w[size_t(k)];
    }
    inline void and_not_with(const Bitset& o) {
        for (int k = 0; k < WORDS; ++k) w[size_t(k)] &= ~o.w[size_t(k)];
    }
    inline int count() const {
        int c = 0;
        for (int k = 0; k < WORDS; ++k) c += __builtin_popcountll(w[size_t(k)]);
        return c;
    }
};

struct BitsetHash {
    size_t operator()(const Bitset& b) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int k = 0; k < WORDS; ++k) {
            uint64_t x = b.w[size_t(k)] + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            h ^= (x ^ (x >> 31)) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return size_t(h);
    }
};

struct RNG {
    uint64_t s;
    explicit RNG(uint64_t seed = 42) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline double next_double() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int next_int(int bound) {
        return bound > 0 ? int(next_u64() % uint64_t(bound)) : 0;
    }
};

struct GraphData {
    int n = 0;
    int C = 0;
    int sum_t = 0;
    std::vector<int> t;
    std::vector<std::vector<int>> succ;
    std::vector<std::vector<int>> pred;
    std::vector<Bitset> pred_mask;   // immediate predecessors
    std::vector<Bitset> pred_all;    // all transitive predecessors
    std::vector<Bitset> succ_all;    // all transitive successors
    std::vector<int> rpw;            // Helgeson-Birnie ranked positional weight (t_i + sum_{j in succ_all} t_j)
    std::vector<int> succ_cnt;       // |succ_all[i]|
    std::vector<int> tail_lb;        // exact minimum stations needed after starting i: ceil((t_i + sum_{s in succ_all} t_s) / C)
    std::vector<int> head_lb;        // exact minimum stations needed to reach i: ceil((t_i + sum_{p in pred_all} t_p) / C)
    std::vector<int> jps_q;          // Jackson Preemptive delivery tail q_i = (tail_lb - 1) * C
    std::vector<int> jps_r;          // Jackson Preemptive release date r_i = (head_lb - 1) * C
    std::vector<std::vector<int>> dom_by; // tasks j that strictly dominate i under Extended Jackson Dominance
};

static GraphData build_graph(int n, int C, const std::vector<int>& t, const std::vector<std::pair<int, int>>& edges, bool reverse_dir) {
    GraphData g;
    g.n = n;
    g.C = C;
    g.t = t;
    g.sum_t = std::accumulate(t.begin(), t.end(), 0);
    const size_t sn = static_cast<size_t>(n);
    g.succ.assign(sn, {});
    g.pred.assign(sn, {});
    g.pred_mask.assign(sn, {});
    g.pred_all.assign(sn, {});
    g.succ_all.assign(sn, {});

    for (auto [u, v] : edges) {
        if (reverse_dir) std::swap(u, v);
        g.succ[size_t(u)].push_back(v);
        g.pred[size_t(v)].push_back(u);
        g.pred_mask[size_t(v)].set(u);
    }

    // Topological order via Kahn's algorithm
    std::vector<int> indeg(sn, 0);
    for (int i = 0; i < n; ++i) indeg[size_t(i)] = int(g.pred[size_t(i)].size());
    std::vector<int> topo;
    topo.reserve(sn);
    for (int i = 0; i < n; ++i) if (indeg[size_t(i)] == 0) topo.push_back(i);
    for (size_t qi = 0; qi < topo.size(); ++qi) {
        int u = topo[qi];
        for (int v : g.succ[size_t(u)]) {
            if (--indeg[size_t(v)] == 0) topo.push_back(v);
        }
    }
    if (int(topo.size()) != n) {
        std::cerr << "FATAL: Precedence graph contains a cycle!\n";
        std::exit(4);
    }

    // Transitive predecessors (forward topo)
    for (int u : topo) {
        for (int p : g.pred[size_t(u)]) {
            g.pred_all[size_t(u)].set(p);
            g.pred_all[size_t(u)].or_with(g.pred_all[size_t(p)]);
        }
    }
    // Transitive successors (reverse topo)
    for (int idx = n - 1; idx >= 0; --idx) {
        int u = topo[size_t(idx)];
        for (int s : g.succ[size_t(u)]) {
            g.succ_all[size_t(u)].set(s);
            g.succ_all[size_t(u)].or_with(g.succ_all[size_t(s)]);
        }
    }

    g.rpw.assign(sn, 0);
    g.succ_cnt.assign(sn, 0);
    g.head_lb.assign(sn, 1);
    g.tail_lb.assign(sn, 1);
    g.jps_r.assign(sn, 0);
    g.jps_q.assign(sn, 0);

    for (int i = 0; i < n; ++i) {
        int sp = g.t[size_t(i)];
        int ss = g.t[size_t(i)];
        int sc = 0;
        for (int j = 0; j < n; ++j) {
            if (g.pred_all[size_t(i)].test(j)) sp += g.t[size_t(j)];
            if (g.succ_all[size_t(i)].test(j)) { ss += g.t[size_t(j)]; sc++; }
        }
        g.rpw[size_t(i)] = ss;
        g.succ_cnt[size_t(i)] = sc;
        g.head_lb[size_t(i)] = (sp + C - 1) / C;
        g.tail_lb[size_t(i)] = (ss + C - 1) / C;
    }
    // Tighten head_lb / tail_lb monotonically along edges (exact!)
    for (int u : topo) {
        for (int v : g.succ[size_t(u)]) {
            if (g.head_lb[size_t(u)] > g.head_lb[size_t(v)]) g.head_lb[size_t(v)] = g.head_lb[size_t(u)];
        }
    }
    for (int idx = n - 1; idx >= 0; --idx) {
        int u = topo[size_t(idx)];
        for (int v : g.succ[size_t(u)]) {
            if (g.tail_lb[size_t(v)] > g.tail_lb[size_t(u)]) g.tail_lb[size_t(u)] = g.tail_lb[size_t(v)];
        }
    }
    for (int i = 0; i < n; ++i) {
        g.jps_r[size_t(i)] = (g.head_lb[size_t(i)] - 1) * C;
        g.jps_q[size_t(i)] = (g.tail_lb[size_t(i)] - 1) * C;
    }

    // Exact Extended Jackson Dominance (Scholl & Klein 1997):
    // Task j strictly dominates task i (if both available) when:
    //   - i and j are precedence-unrelated (not pred/succ of each other),
    //   - t[j] >= t[i],
    //   - succ_all[i] is a subset of succ_all[j],
    //   - tie-break by (t[j] > t[i] || succ_cnt[j] > succ_cnt[i] || j < i) to guarantee acyclicity!
    g.dom_by.assign(sn, {});
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            if (g.pred_all[size_t(i)].test(j) || g.succ_all[size_t(i)].test(j)) continue;
            if (g.t[size_t(j)] < g.t[size_t(i)]) continue;
            if (!g.succ_all[size_t(i)].is_subset_of(g.succ_all[size_t(j)])) continue;
            bool strict = (g.t[size_t(j)] > g.t[size_t(i)]) ||
                          (g.succ_cnt[size_t(j)] > g.succ_cnt[size_t(i)]) ||
                          (j < i);
            if (strict) g.dom_by[size_t(i)].push_back(j);
        }
    }
    return g;
}

// Exact Lower Bounds LB1, LB2, LB3 on any subset of remaining tasks `rem`
static inline int compute_lb123(const GraphData& g, const Bitset& rem) {
    const int C = g.C;
    const int half_c = C / 2;
    const int two_c = 2 * C;
    int sum_t = 0;
    int gt_half = 0, eq_half = 0;
    int w3_sum = 0;

    for (int k = 0; k < WORDS; ++k) {
        uint64_t mask = rem.w[size_t(k)];
        while (mask) {
            int b = __builtin_ctzll(mask);
            mask &= mask - 1;
            int i = (k << 6) | b;
            int ti = g.t[size_t(i)];
            sum_t += ti;
            if (ti * 2 > C) gt_half++;
            else if (ti * 2 == C) eq_half++;

            int t3 = ti * 3;
            if (t3 > two_c) w3_sum += 6;
            else if (t3 == two_c) w3_sum += 4;
            else if (t3 > C) w3_sum += 3;
            else if (t3 == C) w3_sum += 2;
        }
    }
    (void)half_c;
    if (sum_t == 0) return 0;
    int lb1 = (sum_t + C - 1) / C;
    int lb2 = gt_half + (eq_half + 1) / 2;
    int lb3 = (w3_sum + 5) / 6;
    return std::max({lb1, lb2, lb3});
}

// Exact Preemptive Jackson Schedule Lower Bound LB4 (1 | r_j, q_j, pmtn | C_max) on remaining tasks `rem`!
// Every task i in `rem` has valid release date r_i >= 0 (from remaining predecessors) and delivery tail q_i
// (from g.jps_q[i], which depends ONLY on successors of i, all of which are still in `rem`!).
static int compute_lb4_jps(const GraphData& g, const Bitset& rem, bool full_heads) {
    const int C = g.C;
    struct JItem { int r; int p; int q; };
    std::vector<JItem> items;
    items.reserve(static_cast<size_t>(g.n));

    for (int k = 0; k < WORDS; ++k) {
        uint64_t mask = rem.w[size_t(k)];
        while (mask) {
            int b = __builtin_ctzll(mask);
            mask &= mask - 1;
            int i = (k << 6) | b;
            int ri = 0;
            if (full_heads) {
                ri = g.jps_r[size_t(i)];
            } else {
                // Exact residual release date: sum of remaining transitive predecessors of i!
                int sp = g.t[size_t(i)];
                for (int wk = 0; wk < WORDS; ++wk) {
                    uint64_t pm = rem.w[size_t(wk)] & g.pred_all[size_t(i)].w[size_t(wk)];
                    while (pm) {
                        int pb = __builtin_ctzll(pm);
                        pm &= pm - 1;
                        sp += g.t[size_t((wk << 6) | pb)];
                    }
                }
                int h = (sp + C - 1) / C;
                ri = (h - 1) * C;
            }
            items.push_back({ri, g.t[size_t(i)], g.jps_q[size_t(i)]});
        }
    }
    if (items.empty()) return 0;

    std::sort(items.begin(), items.end(), [](const JItem& a, const JItem& b) {
        if (a.r != b.r) return a.r < b.r;
        return a.q > b.q;
    });

    // Exact event-driven preemptive Jackson schedule (O(k^2) max-q selection, exact integer!)
    const int K = int(items.size());
    std::vector<int> rem_p(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) rem_p[size_t(i)] = items[size_t(i)].p;

    int cur_t = 0;
    int next_arr = 0;
    int done = 0;
    int cmax = 0;
    std::vector<int> avail;
    avail.reserve(static_cast<size_t>(K));

    while (done < K) {
        while (next_arr < K && items[size_t(next_arr)].r <= cur_t) {
            avail.push_back(next_arr++);
        }
        if (avail.empty()) {
            cur_t = items[size_t(next_arr)].r;
            continue;
        }
        // Pick available task with largest delivery tail q!
        int best_pos = 0;
        for (int i = 1; i < int(avail.size()); ++i) {
            if (items[size_t(avail[size_t(i)])].q > items[size_t(avail[size_t(best_pos)])].q) best_pos = i;
        }
        int u = avail[size_t(best_pos)];
        int step = rem_p[size_t(u)];
        if (next_arr < K) {
            int until_next = items[size_t(next_arr)].r - cur_t;
            if (until_next < step) step = until_next;
        }
        cur_t += step;
        rem_p[size_t(u)] -= step;
        if (rem_p[size_t(u)] == 0) {
            int fin = cur_t + items[size_t(u)].q;
            if (fin > cmax) cmax = fin;
            avail[size_t(best_pos)] = avail.back();
            avail.pop_back();
            done++;
        }
    }
    return (cmax + C - 1) / C;
}

static int compute_root_blind_lb(const GraphData& gf, const GraphData& gr) {
    Bitset all;
    for (int i = 0; i < gf.n; ++i) all.set(i);
    int lb123 = compute_lb123(gf, all);
    int lb4_f = compute_lb4_jps(gf, all, true);
    int lb4_r = compute_lb4_jps(gr, all, true);
    return std::max({lb123, lb4_f, lb4_r});
}

// Fast exact remaining lower bound inside BBR tree (LB123 + optional LB4 when tight!)
static inline int compute_node_lb(const GraphData& g, const Bitset& rem, int ub_rem) {
    int lb = compute_lb123(g, rem);
    if (lb >= ub_rem) return lb;
    if (lb + 2 >= ub_rem) {
        int lb4 = compute_lb4_jps(g, rem, false);
        if (lb4 > lb) lb = lb4;
    }
    return lb;
}

// Arm 1: Classic Helgeson-Birnie Ranked Positional Weight (RPW, 1961) station-oriented greedy
static int solve_priority_rule(const GraphData& g, const std::vector<double>& prio, std::vector<int>& station_of, int64_t& evals) {
    const int n = g.n;
    const int C = g.C;
    station_of.assign(static_cast<size_t>(n), 0);
    std::vector<int> rem_pred(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) rem_pred[size_t(i)] = int(g.pred[size_t(i)].size());
    std::vector<uint8_t> done(static_cast<size_t>(n), 0);

    int assigned = 0;
    int st = 0;
    while (assigned < n) {
        st++;
        int cap = C;
        while (true) {
            int best_i = -1;
            double best_p = -1e18;
            for (int i = 0; i < n; ++i) {
                if (!done[size_t(i)] && rem_pred[size_t(i)] == 0 && g.t[size_t(i)] <= cap) {
                    evals++;
                    if (prio[size_t(i)] > best_p) {
                        best_p = prio[size_t(i)];
                        best_i = i;
                    }
                }
            }
            if (best_i < 0) break;
            done[size_t(best_i)] = 1;
            station_of[size_t(best_i)] = st;
            cap -= g.t[size_t(best_i)];
            assigned++;
            for (int v : g.succ[size_t(best_i)]) rem_pred[size_t(v)]--;
        }
    }
    return st;
}

// Arm 2: Multi-Rule Classical Talbot-Patterson-Gehrlein Priority Portfolio (best of 6 rules:
// RPW, LPT, MaxSucc, MaxTailLB, Max(t*succ), Reverse RPW)
static int solve_multi_priority(const GraphData& gf, const GraphData& gr, std::vector<int>& best_st, int64_t& evals) {
    const int n = gf.n;
    const size_t sn = static_cast<size_t>(n);
    std::vector<std::vector<double>> rules(5, std::vector<double>(sn));
    for (int i = 0; i < n; ++i) {
        rules[0][size_t(i)] = double(gf.rpw[size_t(i)]);
        rules[1][size_t(i)] = double(gf.t[size_t(i)]) * 1000.0 + double(gf.succ_cnt[size_t(i)]);
        rules[2][size_t(i)] = double(gf.succ_cnt[size_t(i)]) * 1000.0 + double(gf.t[size_t(i)]);
        rules[3][size_t(i)] = double(gf.tail_lb[size_t(i)]) * 10000.0 + double(gf.t[size_t(i)]);
        rules[4][size_t(i)] = double(gf.t[size_t(i)]) * double(gf.succ_cnt[size_t(i)] + 1);
    }
    int best_m = n + 1;
    std::vector<int> cur_st;
    for (const auto& pr : rules) {
        int m = solve_priority_rule(gf, pr, cur_st, evals);
        if (m < best_m) { best_m = m; best_st = cur_st; }
    }
    // 6th rule: Reverse RPW
    std::vector<double> rrpw(sn);
    for (int i = 0; i < n; ++i) rrpw[size_t(i)] = double(gr.rpw[size_t(i)]);
    int mr = solve_priority_rule(gr, rrpw, cur_st, evals);
    if (mr < best_m) {
        best_m = mr;
        best_st.assign(sn, 0);
        for (int i = 0; i < n; ++i) best_st[size_t(i)] = mr + 1 - cur_st[size_t(i)];
    }
    return best_m;
}

// Exact Hoffmann Single-Station Load Enumerator (supports both Classic Hoffmann max-load
// and Modified Hoffmann MHH composite scoring + top-K maximal load generation for BBR/Beam!)
struct StationCand {
    Bitset load_mask;
    int load_sum = 0;
    double score = -1e18;
};

struct StationGenCtx {
    const GraphData& g;
    const std::vector<double>& task_w;
    double gamma = 0.0;
    int max_loads_to_collect = 1;
    int64_t node_limit = 50000;
    int64_t nodes_visited = 0;
    bool use_jackson_dom = true;
    int best_load_sum = -1;
    double best_score = -1e18;
    std::vector<StationCand> cands;
    bool hit_cap = false;

    void dfs(
        int start_idx,
        const std::vector<int>& eligible,
        Bitset& cur_mask,
        Bitset& avail_mask,
        std::vector<int>& rem_pred,
        int cur_load,
        double cur_score,
        int min_skipped_t
    ) {
        if (nodes_visited >= node_limit) { hit_cap = true; return; }
        nodes_visited++;

        bool extended = false;
        const int E = int(eligible.size());
        for (int idx = start_idx; idx < E; ++idx) {
            int u = eligible[size_t(idx)];
            int tu = g.t[size_t(u)];
            if (cur_load + tu > g.C) continue;

            extended = true;
            cur_mask.set(u);
            avail_mask.reset(u);

            // Unlock newly available successors of u (exact single-station precedence propagation!)
            std::vector<int> next_elig;
            next_elig.reserve(size_t(E - idx + int(g.succ[size_t(u)].size())));
            for (int j = idx + 1; j < E; ++j) {
                int wj = eligible[size_t(j)];
                if (cur_load + tu + g.t[size_t(wj)] <= g.C) next_elig.push_back(wj);
            }
            std::vector<int> unlocked;
            for (int v : g.succ[size_t(u)]) {
                if (--rem_pred[size_t(v)] == 0) {
                    unlocked.push_back(v);
                    avail_mask.set(v);
                    if (cur_load + tu + g.t[size_t(v)] <= g.C) next_elig.push_back(v);
                }
            }
            if (!unlocked.empty()) {
                std::sort(next_elig.begin(), next_elig.end(), [&](int a, int b) {
                    if (g.t[size_t(a)] != g.t[size_t(b)]) return g.t[size_t(a)] > g.t[size_t(b)];
                    if (g.rpw[size_t(a)] != g.rpw[size_t(b)]) return g.rpw[size_t(a)] > g.rpw[size_t(b)];
                    return a < b;
                });
            }

            dfs(0, next_elig, cur_mask, avail_mask, rem_pred,
                cur_load + tu, cur_score + task_w[size_t(u)], min_skipped_t);

            for (int v : unlocked) avail_mask.reset(v);
            for (int v : g.succ[size_t(u)]) rem_pred[size_t(v)]++;
            avail_mask.set(u);
            cur_mask.reset(u);

            if (tu < min_skipped_t) min_skipped_t = tu;
            if (nodes_visited >= node_limit) { hit_cap = true; return; }
        }

        if (!extended && !cur_mask.empty()) {
            // Maximal Load Dominance: if a previously skipped available task fits in residual C - cur_load, NOT maximal!
            if (g.C - cur_load >= min_skipped_t) return;

            // Exact Closed-Station Extended Jackson Dominance (Scholl & Klein 1997):
            // A closed maximal station load S is dominated ONLY if some u in S can be replaced by an
            // available task j not in S (dominating u) WITHOUT exceeding cycle time C: cur_load - t[u] + t[j] <= C!
            if (use_jackson_dom) {
                int slack = g.C - cur_load;
                for (int k = 0; k < WORDS; ++k) {
                    uint64_t m = cur_mask.w[size_t(k)];
                    while (m) {
                        int b = __builtin_ctzll(m);
                        m &= m - 1;
                        int u = (k << 6) | b;
                        for (int j : g.dom_by[size_t(u)]) {
                            if (avail_mask.test(j) && g.t[size_t(j)] - g.t[size_t(u)] <= slack) {
                                // Only dominated if u has no successor inside cur_mask (otherwise removing u breaks precedence!)
                                if (cur_mask.disjoint(g.succ_all[size_t(u)])) return;
                            }
                        }
                    }
                }
            }

            double sc = (gamma == -1.0) ? cur_score : (cur_score - gamma);
            if (max_loads_to_collect == 1) {
                if (sc > best_score || (std::abs(sc - best_score) < 1e-9 && cur_load > best_load_sum)) {
                    best_score = sc;
                    best_load_sum = cur_load;
                    if (cands.empty()) cands.push_back({cur_mask, cur_load, sc});
                    else cands[0] = {cur_mask, cur_load, sc};
                    // Early exit once a zero-idle station (cur_load == C) is found!
                    if (gamma == -1.0 && cur_load == g.C) { nodes_visited = node_limit; return; }
                }
            } else {
                cands.push_back({cur_mask, cur_load, sc});
                if (int(cands.size()) > max_loads_to_collect * 4) {
                    std::partial_sort(cands.begin(), cands.begin() + max_loads_to_collect, cands.end(),
                        [](const StationCand& a, const StationCand& b) { return a.score > b.score; });
                    cands.resize(static_cast<size_t>(max_loads_to_collect));
                }
            }
        }
    }
};

static std::vector<StationCand> enumerate_station_loads(
    const GraphData& g,
    const Bitset& assigned,
    const std::vector<double>& task_w,
    double gamma,
    int max_loads,
    int64_t node_limit,
    bool use_jackson_dom,
    int64_t& total_evals,
    bool* out_truncated = nullptr
) {
    const int n = g.n;
    std::vector<int> rem_pred(static_cast<size_t>(n), 0);
    std::vector<int> eligible;
    Bitset avail_mask;
    eligible.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (assigned.test(i)) continue;
        int cnt = 0;
        for (int p : g.pred[size_t(i)]) if (!assigned.test(p)) cnt++;
        rem_pred[size_t(i)] = cnt;
        if (cnt == 0) {
            avail_mask.set(i);
            eligible.push_back(i);
        }
    }
    std::sort(eligible.begin(), eligible.end(), [&](int a, int b) {
        if (g.t[size_t(a)] != g.t[size_t(b)]) return g.t[size_t(a)] > g.t[size_t(b)];
        if (g.rpw[size_t(a)] != g.rpw[size_t(b)]) return g.rpw[size_t(a)] > g.rpw[size_t(b)];
        return a < b;
    });

    StationGenCtx ctx{g, task_w, gamma, max_loads, node_limit, 0, use_jackson_dom, -1, -1e18, {}, false};
    Bitset cur_mask;
    ctx.dfs(0, eligible, cur_mask, avail_mask, rem_pred, 0, 0.0, std::numeric_limits<int>::max());
    total_evals += ctx.nodes_visited;
    if (out_truncated) *out_truncated = ctx.hit_cap;

    if (ctx.cands.empty() && !eligible.empty()) {
        // Fallback safety (should only trigger if node_limit hit before any maximal leaf)
        Bitset fb;
        int ld = 0;
        for (int u : eligible) {
            if (ld + g.t[size_t(u)] <= g.C) { fb.set(u); ld += g.t[size_t(u)]; }
        }
        ctx.cands.push_back({fb, ld, double(ld)});
    }
    if (int(ctx.cands.size()) > max_loads) {
        std::partial_sort(ctx.cands.begin(), ctx.cands.begin() + max_loads, ctx.cands.end(),
            [](const StationCand& a, const StationCand& b) { return a.score > b.score; });
        ctx.cands.resize(static_cast<size_t>(max_loads));
    } else {
        std::sort(ctx.cands.begin(), ctx.cands.end(),
            [](const StationCand& a, const StationCand& b) { return a.score > b.score; });
    }
    return ctx.cands;
}

// Arm 3: Classic Single-Pass Forward Hoffmann Heuristic (1963: exact max-load station packing!)
static int solve_hoffmann_single(
    const GraphData& g,
    const std::vector<double>& task_w,
    double gamma,
    int64_t per_station_limit,
    std::vector<int>& station_of,
    int64_t& evals
) {
    const int n = g.n;
    station_of.assign(static_cast<size_t>(n), 0);
    Bitset assigned;
    int assigned_cnt = 0;
    int st = 0;
    while (assigned_cnt < n) {
        st++;
        auto cands = enumerate_station_loads(g, assigned, task_w, gamma, 1, per_station_limit, true, evals);
        const Bitset& pick = cands[0].load_mask;
        for (int k = 0; k < WORDS; ++k) {
            uint64_t m = pick.w[size_t(k)];
            while (m) {
                int b = __builtin_ctzll(m);
                m &= m - 1;
                int u = (k << 6) | b;
                station_of[size_t(u)] = st;
                assigned.set(u);
                assigned_cnt++;
            }
        }
    }
    return st;
}

static std::vector<double> make_mhh_weights(const GraphData& g, double alpha, double beta, double gamma_task, double noise_scale, RNG* rng) {
    const int n = g.n;
    std::vector<double> w(static_cast<size_t>(n));
    double max_rpw = 1.0, max_sc = 1.0;
    for (int i = 0; i < n; ++i) {
        max_rpw = std::max(max_rpw, double(g.rpw[size_t(i)]));
        max_sc = std::max(max_sc, double(g.succ_cnt[size_t(i)]));
    }
    for (int i = 0; i < n; ++i) {
        // Sewell-Jacobson (2012) Modified Hoffmann per-task score:
        // Positive t_i + alpha*rpw + beta*succ_cnt MINUS per-task filler-preservation penalty gamma_task!
        // Subtracting gamma_task per task favors larger tasks early and preserves small filler tasks for tight final stations!
        double base = double(g.t[size_t(i)])
                    + alpha * double(g.C) * (double(g.rpw[size_t(i)]) / max_rpw)
                    + beta * double(g.C) * (double(g.succ_cnt[size_t(i)]) / max_sc)
                    - gamma_task * double(g.C);
        if (rng != nullptr && noise_scale > 0.0) {
            base *= (1.0 + noise_scale * (rng->next_double() - 0.5));
        }
        w[size_t(i)] = base;
    }
    return w;
}

// Exact Station-Oriented Branch, Bound, and Remember (BBR) in a given direction (forward or reverse)!
// Uses:
//   - Exact LB1/LB2/LB3/LB4 pruning at every station state,
//   - Exact Zobrist-hashed 320-bit state dominance memory table (zero false pruning!),
//   - Maximal-Load + Extended Jackson Dominance,
//   - Tracks `exact_complete`: if true when returning, global optimality is 100% MATHEMATICALLY PROVEN!
struct BBRState {
    const GraphData& g;
    bool is_rev;
    int root_lb;
    std::atomic<int>& global_ub;
    std::vector<double> task_w;
    double deadline_sec;
    std::chrono::steady_clock::time_point t0;
    int max_branch_per_node;
    int64_t per_station_gen_limit;

    std::unordered_map<Bitset, int, BitsetHash> memo; // best (smallest) station depth seen for `assigned`
    std::vector<std::vector<StationCand>> depth_cands;
    int best_local_m = std::numeric_limits<int>::max();
    std::vector<int> best_local_st;
    std::vector<int> cur_st;
    int64_t bbr_nodes = 0;
    int64_t evals = 0;
    bool exact_complete = true;

    void dfs(int depth, const Bitset& assigned, const Bitset& remaining) {
        if (remaining.empty()) {
            if (depth < best_local_m) {
                best_local_m = depth;
                best_local_st = cur_st;
                int gub = global_ub.load(std::memory_order_relaxed);
                while (depth < gub && !global_ub.compare_exchange_weak(gub, depth)) {}
            }
            return;
        }

        int cur_ub = global_ub.load(std::memory_order_relaxed);
        if (cur_ub <= root_lb) return;
        if (depth + 1 >= cur_ub) return;

        // Time check every 32 BBR nodes
        if ((++bbr_nodes & 31) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) { exact_complete = false; return; }
        }

        // Exact LB1/LB2/LB3/LB4 pruning!
        int lb_rem = compute_node_lb(g, remaining, cur_ub - depth);
        if (depth + lb_rem >= cur_ub) return;

        // Exact State Dominance Memory Table (Branch, Bound, and Remember!)
        auto it = memo.find(assigned);
        if (it != memo.end()) {
            if (it->second <= depth) return;
            it->second = depth;
        } else {
            if (memo.size() < 400000) memo.emplace(assigned, depth);
        }

        bool trunc = false;
        if (size_t(depth) >= depth_cands.size()) depth_cands.resize(static_cast<size_t>(depth + 8));
        depth_cands[size_t(depth)] = enumerate_station_loads(
            g, assigned, task_w, 0.015 * double(g.C),
            max_branch_per_node, per_station_gen_limit, true, evals, &trunc
        );
        if (trunc || int(depth_cands[size_t(depth)].size()) >= max_branch_per_node) exact_complete = false;

        const size_t n_cands = depth_cands[size_t(depth)].size();
        for (size_t ci = 0; ci < n_cands; ++ci) {
            cur_ub = global_ub.load(std::memory_order_relaxed);
            if (cur_ub <= root_lb || depth + 1 >= cur_ub) return;

            const Bitset mask = depth_cands[size_t(depth)][ci].load_mask;
            Bitset next_assigned = assigned;
            next_assigned.or_with(mask);
            Bitset next_rem = remaining;
            next_rem.and_not_with(mask);

            for (int k = 0; k < WORDS; ++k) {
                uint64_t m = mask.w[size_t(k)];
                while (m) {
                    int b = __builtin_ctzll(m);
                    m &= m - 1;
                    cur_st[size_t((k << 6) | b)] = depth + 1;
                }
            }
            dfs(depth + 1, next_assigned, next_rem);
            if (!exact_complete) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= deadline_sec) return;
            }
        }
    }
};

// Beam-Hoffmann Search (diverse width-W station-by-station beam search with exact LB pruning & state deduplication!)
static int run_beam_hoffmann(
    const GraphData& g,
    const std::vector<double>& task_w,
    double gamma,
    int beam_width,
    int branch_k,
    int64_t gen_limit,
    int root_lb,
    std::atomic<int>& global_ub,
    std::vector<int>& out_st,
    int64_t& evals,
    const std::chrono::steady_clock::time_point& t0,
    double deadline_sec
) {
    struct BeamNode {
        Bitset assigned;
        Bitset rem;
        std::vector<int> st;
        double cum_score;
        int lb_tot;
    };
    const int n = g.n;
    Bitset all;
    for (int i = 0; i < n; ++i) all.set(i);

    std::vector<BeamNode> layer;
    layer.push_back({Bitset{}, all, std::vector<int>(static_cast<size_t>(n), 0), 0.0, root_lb});

    for (int depth = 0; depth < n; ++depth) {
        int cur_ub = global_ub.load(std::memory_order_relaxed);
        if (cur_ub <= root_lb || depth >= cur_ub) return cur_ub;
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= deadline_sec) return cur_ub;

        std::vector<BeamNode> next_layer;
        std::unordered_map<Bitset, double, BitsetHash> seen;

        for (const auto& node : layer) {
            if (node.rem.empty()) {
                out_st = node.st;
                int gub = global_ub.load(std::memory_order_relaxed);
                while (depth < gub && !global_ub.compare_exchange_weak(gub, depth)) {}
                return depth;
            }
            auto cands = enumerate_station_loads(g, node.assigned, task_w, gamma, branch_k, gen_limit, true, evals);
            for (const auto& cand : cands) {
                Bitset na = node.assigned;
                na.or_with(cand.load_mask);
                Bitset nr = node.rem;
                nr.and_not_with(cand.load_mask);

                if (nr.empty()) {
                    out_st = node.st;
                    for (int k = 0; k < WORDS; ++k) {
                        uint64_t m = cand.load_mask.w[size_t(k)];
                        while (m) {
                            int b = __builtin_ctzll(m);
                            m &= m - 1;
                            out_st[size_t((k << 6) | b)] = depth + 1;
                        }
                    }
                    int gub = global_ub.load(std::memory_order_relaxed);
                    while (depth + 1 < gub && !global_ub.compare_exchange_weak(gub, depth + 1)) {}
                    return depth + 1;
                }

                int lb_rem = compute_lb123(g, nr);
                if (depth + 1 + lb_rem >= global_ub.load(std::memory_order_relaxed)) continue;

                double sc = node.cum_score + cand.score;
                auto it = seen.find(na);
                if (it != seen.end() && it->second >= sc) continue;
                seen[na] = sc;

                std::vector<int> nst = node.st;
                for (int k = 0; k < WORDS; ++k) {
                    uint64_t m = cand.load_mask.w[size_t(k)];
                    while (m) {
                        int b = __builtin_ctzll(m);
                        m &= m - 1;
                        nst[size_t((k << 6) | b)] = depth + 1;
                    }
                }
                next_layer.push_back({na, nr, std::move(nst), sc, depth + 1 + lb_rem});
            }
        }
        if (next_layer.empty()) break;
        std::sort(next_layer.begin(), next_layer.end(), [](const BeamNode& a, const BeamNode& b) {
            if (a.lb_tot != b.lb_tot) return a.lb_tot < b.lb_tot;
            return a.cum_score > b.cum_score;
        });
        if (int(next_layer.size()) > beam_width) next_layer.resize(static_cast<size_t>(beam_width));
        layer.swap(next_layer);
    }
    return global_ub.load(std::memory_order_relaxed);
}

// Paradigm 2: Exact O(1) Precedence-Interval K-Station Feasibility Squeezing Tabu Search (SQUEEZE-TABU)!
// Given a target station count K < global_ub, maintains a 100% precedence-feasible assignment
// st[0..n-1] in [1..K] and drives exact total overload energy E(s) = sum_k max(0, load[k] - C) -> 0
// via O(1) feasible-interval 1-Relocate + 2-Swap moves with adaptive tabu tenure + smooth quadratic
// tie-breaking E2 = sum_k max(0, load[k] - C)^2! Whenever E(s) == 0, we obtain a 100% valid K-station
// SALBP-1 solution!
static bool run_squeeze_tabu(
    const GraphData& g,
    int K,
    const std::vector<int>& init_st,
    std::vector<int>& out_st,
    int root_lb,
    std::atomic<int>& global_ub,
    RNG& rng,
    int64_t& evals,
    const std::chrono::steady_clock::time_point& t0,
    double deadline_sec,
    int max_iters
) {
    const int n = g.n;
    const int C = g.C;
    if (K < root_lb || K <= 0 || K >= global_ub.load(std::memory_order_relaxed)) return false;

    // Initialize a strictly precedence-feasible assignment into [1..K] with balanced station loads!
    std::vector<int> st(static_cast<size_t>(n), 1);
    int init_mode = rng.next_int(3);
    if (init_mode == 0 && !init_st.empty()) {
        int max_init = 1;
        for (int s : init_st) if (s > max_init) max_init = s;
        for (int i = 0; i < n; ++i) {
            int ns = 1 + ((init_st[size_t(i)] - 1) * K) / std::max(1, max_init);
            if (ns > K) ns = K;
            st[size_t(i)] = ns;
        }
    } else if (init_mode == 1 && !init_st.empty()) {
        // Shift a random station boundary k_split by -1 so overload lands in the middle instead of always at K
        int max_init = 1;
        for (int s : init_st) if (s > max_init) max_init = s;
        int cut = 1 + rng.next_int(std::max(1, max_init - 1));
        for (int i = 0; i < n; ++i) {
            int s = init_st[size_t(i)];
            if (s > cut) s--;
            if (s > K) s = K;
            st[size_t(i)] = s;
        }
    } else {
        // Balanced topological greedy into K stations targeting avg_load = sum_t / K
        std::vector<int> rem_p(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) rem_p[size_t(i)] = int(g.pred[size_t(i)].size());
        std::vector<uint8_t> used(static_cast<size_t>(n), 0);
        int cur_k = 1, cur_ld = 0, rem_sum = g.sum_t;
        for (int step = 0; step < n; ++step) {
            int best_u = -1;
            double best_p = -1e18;
            for (int i = 0; i < n; ++i) {
                if (!used[size_t(i)] && rem_p[size_t(i)] == 0) {
                    double p = double(g.rpw[size_t(i)]) + double(g.t[size_t(i)]) * (0.5 + rng.next_double());
                    if (p > best_p) { best_p = p; best_u = i; }
                }
            }
            int rem_k = std::max(1, K - cur_k + 1);
            int target_ld = std::min(C, (rem_sum + rem_k - 1) / rem_k);
            if (cur_k < K && cur_ld > 0 && cur_ld + g.t[size_t(best_u)] > C && cur_ld >= target_ld * 8 / 10) {
                cur_k++;
                cur_ld = 0;
            }
            used[size_t(best_u)] = 1;
            st[size_t(best_u)] = cur_k;
            cur_ld += g.t[size_t(best_u)];
            rem_sum -= g.t[size_t(best_u)];
            for (int v : g.succ[size_t(best_u)]) rem_p[size_t(v)]--;
        }
    }

    std::vector<int> load(static_cast<size_t>(K + 1), 0);
    for (int i = 0; i < n; ++i) load[size_t(st[size_t(i)])] += g.t[size_t(i)];
    std::vector<int64_t> st_pen(static_cast<size_t>(K + 1), 1);

    auto overload_of = [&](int ld) -> int64_t {
        int ov = ld - C;
        return ov > 0 ? int64_t(ov) : 0LL;
    };
    auto energy_of = [&](int k, int ld) -> int64_t {
        int64_t ov = overload_of(ld);
        return st_pen[size_t(k)] * (ov * ov + ov * 4LL);
    };

    int64_t cur_ov = 0;
    int64_t cur_e = 0;
    for (int k = 1; k <= K; ++k) {
        cur_ov += overload_of(load[size_t(k)]);
        cur_e += energy_of(k, load[size_t(k)]);
    }
    if (cur_ov == 0) {
        std::vector<int> remap(static_cast<size_t>(K + 1), 0);
        int nk = 0;
        for (int k = 1; k <= K; ++k) if (load[size_t(k)] > 0) remap[size_t(k)] = ++nk;
        for (int i = 0; i < n; ++i) st[size_t(i)] = remap[size_t(st[size_t(i)])];
        out_st = std::move(st);
        return true;
    }

    std::vector<int> tabu(static_cast<size_t>(n) * static_cast<size_t>(K + 1), 0);
    std::vector<int> L_bound(static_cast<size_t>(n));
    std::vector<int> R_bound(static_cast<size_t>(n));
    int64_t best_ov = cur_ov;
    int no_imp = 0;

    for (int iter = 1; iter <= max_iters; ++iter) {
        if ((iter & 63) == 0) {
            if (global_ub.load(std::memory_order_relaxed) <= K) return false;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= deadline_sec) return false;
        }

        // Adaptive Guided Local Search penalty boost on persistent bottleneck stations!
        if (no_imp > 0 && (no_imp % 35) == 0) {
            for (int k = 1; k <= K; ++k) {
                if (load[size_t(k)] > C && st_pen[size_t(k)] < 32) st_pen[size_t(k)]++;
            }
            cur_e = 0;
            for (int k = 1; k <= K; ++k) cur_e += energy_of(k, load[size_t(k)]);
        }

        for (int i = 0; i < n; ++i) {
            int lb = 1;
            for (int p : g.pred[size_t(i)]) if (st[size_t(p)] > lb) lb = st[size_t(p)];
            int rb = K;
            for (int v : g.succ[size_t(i)]) if (st[size_t(v)] < rb) rb = st[size_t(v)];
            L_bound[size_t(i)] = lb;
            R_bound[size_t(i)] = rb;
        }

        int best_type = 0; // 1 = relocate(u -> dst), 2 = swap(u, v), 3 = chain-push(u -> su +/- 1)
        int best_u = -1, best_v = -1, best_dst = -1;
        int64_t best_de = std::numeric_limits<int64_t>::max();
        int tie_cnt = 0;

        // 1. Evaluate 1-Relocate moves
        bool scan_all = (no_imp >= 15);
        for (int u = 0; u < n; ++u) {
            int su = st[size_t(u)];
            if (!scan_all && load[size_t(su)] <= C) continue;
            int lb = L_bound[size_t(u)], rb = R_bound[size_t(u)];
            if (lb == rb) continue;
            int tu = g.t[size_t(u)];
            int64_t e_su_old = energy_of(su, load[size_t(su)]);
            int64_t d_su = energy_of(su, load[size_t(su)] - tu) - e_su_old;
            int64_t dov_su = overload_of(load[size_t(su)] - tu) - overload_of(load[size_t(su)]);

            for (int dst = lb; dst <= rb; ++dst) {
                if (dst == su) continue;
                int64_t de = d_su + energy_of(dst, load[size_t(dst)] + tu) - energy_of(dst, load[size_t(dst)]);
                int64_t dov = dov_su + overload_of(load[size_t(dst)] + tu) - overload_of(load[size_t(dst)]);
                evals++;
                bool is_tabu = (tabu[size_t(u) * size_t(K + 1) + size_t(dst)] > iter);
                if (is_tabu && cur_ov + dov >= best_ov) continue;
                if (de < best_de) {
                    best_de = de; best_type = 1; best_u = u; best_dst = dst; tie_cnt = 1;
                } else if (de == best_de) {
                    tie_cnt++;
                    if (rng.next_int(tie_cnt) == 0) { best_type = 1; best_u = u; best_dst = dst; }
                }
            }
        }

        // 2. Evaluate O(1) Precedence-Feasible 2-Swaps
        std::vector<int> ov_tasks;
        ov_tasks.reserve(static_cast<size_t>(n));
        for (int u = 0; u < n; ++u) {
            if (load[size_t(st[size_t(u)])] > C) ov_tasks.push_back(u);
        }
        for (int u : ov_tasks) {
            int su = st[size_t(u)];
            int tu = g.t[size_t(u)];
            int lu = L_bound[size_t(u)], ru = R_bound[size_t(u)];
            int64_t e_su_old = energy_of(su, load[size_t(su)]);
            int64_t ov_su_old = overload_of(load[size_t(su)]);
            for (int v = 0; v < n; ++v) {
                int sv = st[size_t(v)];
                if (sv == su) continue;
                if (sv < lu || sv > ru) continue;
                if (su < L_bound[size_t(v)] || su > R_bound[size_t(v)]) continue;
                int tv = g.t[size_t(v)];
                if (tu == tv) continue;
                if (g.pred_mask[size_t(u)].test(v) || g.pred_mask[size_t(v)].test(u)) continue;

                int64_t de = (energy_of(su, load[size_t(su)] - tu + tv) - e_su_old)
                           + (energy_of(sv, load[size_t(sv)] - tv + tu) - energy_of(sv, load[size_t(sv)]));
                int64_t dov = (overload_of(load[size_t(su)] - tu + tv) - ov_su_old)
                            + (overload_of(load[size_t(sv)] - tv + tu) - overload_of(load[size_t(sv)]));
                evals++;
                bool is_tabu = (tabu[size_t(u) * size_t(K + 1) + size_t(sv)] > iter) &&
                               (tabu[size_t(v) * size_t(K + 1) + size_t(su)] > iter);
                if (is_tabu && cur_ov + dov >= best_ov) continue;
                if (de < best_de) {
                    best_de = de; best_type = 2; best_u = u; best_v = v; tie_cnt = 1;
                } else if (de == best_de) {
                    tie_cnt++;
                    if (rng.next_int(tie_cnt) == 0) { best_type = 2; best_u = u; best_v = v; }
                }
            }
        }

        // 3. Chain-Push Move (breaks precedence deadlocks in overloaded stations!):
        // Push u + all same-station transitive successors to su + 1 (or same-station predecessors to su - 1)!
        for (int u : ov_tasks) {
            int su = st[size_t(u)];
            // Try pushing forward to su + 1 if u was blocked only by same-station successors
            if (su < K && R_bound[size_t(u)] == su) {
                int sum_blk = g.t[size_t(u)];
                bool ok = true;
                for (int w = 0; w < n; ++w) {
                    if (w != u && st[size_t(w)] == su && g.succ_all[size_t(u)].test(w)) {
                        if (R_bound[size_t(w)] < su) { ok = false; break; }
                        sum_blk += g.t[size_t(w)];
                    }
                }
                if (ok && sum_blk < load[size_t(su)]) {
                    int dst = su + 1;
                    int64_t de = (energy_of(su, load[size_t(su)] - sum_blk) - energy_of(su, load[size_t(su)]))
                               + (energy_of(dst, load[size_t(dst)] + sum_blk) - energy_of(dst, load[size_t(dst)]));
                    int64_t dov = (overload_of(load[size_t(su)] - sum_blk) - overload_of(load[size_t(su)]))
                                + (overload_of(load[size_t(dst)] + sum_blk) - overload_of(load[size_t(dst)]));
                    evals++;
                    bool is_tabu = (tabu[size_t(u) * size_t(K + 1) + size_t(dst)] > iter);
                    if (!is_tabu || cur_ov + dov < best_ov) {
                        if (de < best_de) { best_de = de; best_type = 3; best_u = u; best_dst = dst; tie_cnt = 1; }
                    }
                }
            }
            // Try pushing backward to su - 1 if u was blocked only by same-station predecessors
            if (su > 1 && L_bound[size_t(u)] == su) {
                int sum_blk = g.t[size_t(u)];
                bool ok = true;
                for (int w = 0; w < n; ++w) {
                    if (w != u && st[size_t(w)] == su && g.pred_all[size_t(u)].test(w)) {
                        if (L_bound[size_t(w)] > su) { ok = false; break; }
                        sum_blk += g.t[size_t(w)];
                    }
                }
                if (ok && sum_blk < load[size_t(su)]) {
                    int dst = su - 1;
                    int64_t de = (energy_of(su, load[size_t(su)] - sum_blk) - energy_of(su, load[size_t(su)]))
                               + (energy_of(dst, load[size_t(dst)] + sum_blk) - energy_of(dst, load[size_t(dst)]));
                    int64_t dov = (overload_of(load[size_t(su)] - sum_blk) - overload_of(load[size_t(su)]))
                                + (overload_of(load[size_t(dst)] + sum_blk) - overload_of(load[size_t(dst)]));
                    evals++;
                    bool is_tabu = (tabu[size_t(u) * size_t(K + 1) + size_t(dst)] > iter);
                    if (!is_tabu || cur_ov + dov < best_ov) {
                        if (de < best_de) { best_de = de; best_type = 3; best_u = u; best_dst = dst; tie_cnt = 1; }
                    }
                }
            }
        }

        // 4. Exact 1D Subset-Sum 2-Station Multi-Swap Re-Packing (EXACT-2ST-DP):
        // Whenever an overloaded station k1 and an underloaded station k2 share free tasks
        // (tasks in k1 with k2 in [L, R] and tasks in k2 with k1 in [L, R], mutually independent),
        // an exact subset-sum DP performs an arbitrary p-for-q multi-task re-partition between k1 and k2!
        if ((iter & 7) == 0 && !ov_tasks.empty()) {
            // Collect overloaded and underloaded stations
            std::vector<int> ov_st, un_st;
            for (int k = 1; k <= K; ++k) {
                if (load[size_t(k)] > C) ov_st.push_back(k);
                else if (load[size_t(k)] < C) un_st.push_back(k);
            }
            bool repacked = false;
            int tries = std::min(int(ov_st.size()), 4);
            for (int ti = 0; ti < tries && !repacked; ++ti) {
                int k1 = ov_st[size_t(rng.next_int(int(ov_st.size())))];
                if (un_st.empty()) break;
                // Prefer nearby underloaded stations (especially k1-1, k1+1) plus random underloaded station
                std::vector<int> cand_k2;
                if (k1 > 1 && load[size_t(k1 - 1)] < C) cand_k2.push_back(k1 - 1);
                if (k1 < K && load[size_t(k1 + 1)] < C) cand_k2.push_back(k1 + 1);
                cand_k2.push_back(un_st[size_t(rng.next_int(int(un_st.size())))]);
                for (int k2 : cand_k2) {
                    if (k2 == k1) continue;
                    std::vector<int> pool;
                    for (int i = 0; i < n; ++i) {
                        int si = st[size_t(i)];
                        if ((si == k1 && L_bound[size_t(i)] <= k2 && k2 <= R_bound[size_t(i)]) ||
                            (si == k2 && L_bound[size_t(i)] <= k1 && k1 <= R_bound[size_t(i)])) {
                            // Keep pool mutually precedence-independent (exact zero-violation guarantee!)
                            bool indep = true;
                            for (int prev : pool) {
                                if (g.pred_all[size_t(i)].test(prev) || g.succ_all[size_t(i)].test(prev)) {
                                    indep = false;
                                    break;
                                }
                            }
                            if (indep) pool.push_back(i);
                            if (int(pool.size()) >= 24) break;
                        }
                    }
                    if (pool.size() < 3) continue;
                    int sum_p1 = 0, sum_p2 = 0;
                    for (int i : pool) {
                        if (st[size_t(i)] == k1) sum_p1 += g.t[size_t(i)];
                        else sum_p2 += g.t[size_t(i)];
                    }
                    int base1 = load[size_t(k1)] - sum_p1;
                    int base2 = load[size_t(k2)] - sum_p2;
                    int sum_pool = sum_p1 + sum_p2;
                    int cap_dp = std::min(sum_pool, std::max(0, C - base1) + 64);
                    if (cap_dp <= 0 || cap_dp > 16000) continue;

                    std::vector<int> parent_item(static_cast<size_t>(cap_dp + 1), -2);
                    std::vector<int> parent_prev(static_cast<size_t>(cap_dp + 1), -1);
                    parent_item[0] = -1;
                    for (int pi = 0; pi < int(pool.size()); ++pi) {
                        int w = g.t[size_t(pool[size_t(pi)])];
                        for (int s = cap_dp; s >= w; --s) {
                            if (parent_item[size_t(s)] == -2 && parent_item[size_t(s - w)] != -2) {
                                parent_item[size_t(s)] = pi;
                                parent_prev[size_t(s)] = s - w;
                            }
                        }
                    }
                    evals += int64_t(pool.size()) * int64_t(cap_dp);

                    int64_t cur_pair_ov = overload_of(load[size_t(k1)]) + overload_of(load[size_t(k2)]);
                    int64_t cur_pair_e = energy_of(k1, load[size_t(k1)]) + energy_of(k2, load[size_t(k2)]);
                    int best_s = -1;
                    int64_t best_pe = cur_pair_e;
                    for (int s = 0; s <= cap_dp; ++s) {
                        if (parent_item[size_t(s)] == -2) continue;
                        int nl1 = base1 + s;
                        int nl2 = base2 + (sum_pool - s);
                        int64_t nov = overload_of(nl1) + overload_of(nl2);
                        int64_t ne = energy_of(k1, nl1) + energy_of(k2, nl2);
                        if (nov < cur_pair_ov && ne < best_pe) {
                            best_pe = ne;
                            best_s = s;
                        }
                    }
                    if (best_s >= 0) {
                        std::vector<uint8_t> in_k1(pool.size(), 0);
                        int cs = best_s;
                        while (cs > 0) {
                            int pi = parent_item[size_t(cs)];
                            in_k1[size_t(pi)] = 1;
                            cs = parent_prev[size_t(cs)];
                        }
                        for (size_t pi = 0; pi < pool.size(); ++pi) {
                            int u = pool[pi];
                            int old_s = st[size_t(u)];
                            int new_s = in_k1[pi] ? k1 : k2;
                            if (old_s != new_s) {
                                load[size_t(old_s)] -= g.t[size_t(u)];
                                load[size_t(new_s)] += g.t[size_t(u)];
                                st[size_t(u)] = new_s;
                            }
                        }
                        cur_ov = 0; cur_e = 0;
                        for (int k = 1; k <= K; ++k) {
                            cur_ov += overload_of(load[size_t(k)]);
                            cur_e += energy_of(k, load[size_t(k)]);
                        }
                        if (cur_ov == 0) {
                            std::vector<int> remap(static_cast<size_t>(K + 1), 0);
                            int nk = 0;
                            for (int k = 1; k <= K; ++k) if (load[size_t(k)] > 0) remap[size_t(k)] = ++nk;
                            for (int i = 0; i < n; ++i) st[size_t(i)] = remap[size_t(st[size_t(i)])];
                            out_st = std::move(st);
                            return true;
                        }
                        if (cur_ov < best_ov) { best_ov = cur_ov; no_imp = 0; }
                        repacked = true;
                        break;
                    }
                }
            }
            if (repacked) continue;
        }

        if (best_type == 0) {
            int u = rng.next_int(n);
            int lb = L_bound[size_t(u)], rb = R_bound[size_t(u)];
            if (lb < rb) {
                int su = st[size_t(u)];
                int dst = lb + rng.next_int(rb - lb + 1);
                if (dst != su) {
                    load[size_t(su)] -= g.t[size_t(u)];
                    load[size_t(dst)] += g.t[size_t(u)];
                    st[size_t(u)] = dst;
                }
            }
            cur_e = 0; cur_ov = 0;
            for (int k = 1; k <= K; ++k) {
                cur_ov += overload_of(load[size_t(k)]);
                cur_e += energy_of(k, load[size_t(k)]);
            }
            no_imp++;
            continue;
        }

        int tenure = 6 + rng.next_int(14);
        if (best_type == 1) {
            int su = st[size_t(best_u)];
            int tu = g.t[size_t(best_u)];
            load[size_t(su)] -= tu;
            load[size_t(best_dst)] += tu;
            st[size_t(best_u)] = best_dst;
            tabu[size_t(best_u) * size_t(K + 1) + size_t(su)] = iter + tenure;
        } else if (best_type == 2) {
            int su = st[size_t(best_u)], sv = st[size_t(best_v)];
            int tu = g.t[size_t(best_u)], tv = g.t[size_t(best_v)];
            load[size_t(su)] += tv - tu;
            load[size_t(sv)] += tu - tv;
            st[size_t(best_u)] = sv;
            st[size_t(best_v)] = su;
            tabu[size_t(best_u) * size_t(K + 1) + size_t(su)] = iter + tenure;
            tabu[size_t(best_v) * size_t(K + 1) + size_t(sv)] = iter + tenure;
        } else {
            int su = st[size_t(best_u)];
            bool fwd = (best_dst > su);
            for (int w = 0; w < n; ++w) {
                if (w == best_u || (st[size_t(w)] == su && (fwd ? g.succ_all[size_t(best_u)].test(w) : g.pred_all[size_t(best_u)].test(w)))) {
                    load[size_t(su)] -= g.t[size_t(w)];
                    load[size_t(best_dst)] += g.t[size_t(w)];
                    st[size_t(w)] = best_dst;
                    tabu[size_t(w) * size_t(K + 1) + size_t(su)] = iter + tenure;
                }
            }
        }

        cur_ov = 0; cur_e = 0;
        for (int k = 1; k <= K; ++k) {
            cur_ov += overload_of(load[size_t(k)]);
            cur_e += energy_of(k, load[size_t(k)]);
        }

        if (cur_ov == 0) {
            std::vector<int> remap(static_cast<size_t>(K + 1), 0);
            int nk = 0;
            for (int k = 1; k <= K; ++k) if (load[size_t(k)] > 0) remap[size_t(k)] = ++nk;
            for (int i = 0; i < n; ++i) st[size_t(i)] = remap[size_t(st[size_t(i)])];
            out_st = std::move(st);
            return true;
        }
        if (cur_ov < best_ov) { best_ov = cur_ov; no_imp = 0; }
        else { no_imp++; }
    }
    return false;
}

struct SolveResult {
    int num_stations = 0;
    int blind_lb = 0;
    bool proven_opt = false;
    std::vector<int> station_of;
    int64_t evals = 0;
    int64_t bbr_nodes = 0;
    double elapsed_sec = 0.0;
};

static SolveResult solve_prism(
    const GraphData& gf,
    const GraphData& gr,
    double budget_sec,
    int threads,
    uint64_t seed
) {
    auto t0 = std::chrono::steady_clock::now();
    const int n = gf.n;
    const int root_lb = compute_root_blind_lb(gf, gr);
    int64_t tot_evals = 0;
    int64_t tot_nodes = 0;

    // Step 1: Fast Bidirectional Modified-Hoffmann (MHH) Warm-Start Sweep with Sewell-Jacobson
    // per-task filler-preservation penalty gamma_task (< 15 ms!)
    std::vector<int> best_st;
    int best_m = solve_multi_priority(gf, gr, best_st, tot_evals);

    struct MHHSpec { double al; double be; double gam; bool exact_zero_idle; };
    const std::array<MHHSpec, 14> mhh_grid = {{
        {0.00, 0.00, 0.000, true},
        {0.01, 0.005, 0.005, false},
        {0.02, 0.010, 0.010, false},
        {0.03, 0.015, 0.015, false},
        {0.05, 0.020, 0.020, false},
        {0.08, 0.030, 0.030, false},
        {0.02, 0.005, 0.040, false},
        {0.04, 0.010, 0.060, false},
        {0.01, 0.020, 0.025, false},
        {0.00, 0.000, 0.015, false},
        {0.00, 0.000, 0.035, false},
        {0.10, 0.040, 0.010, false},
        {0.005, 0.002, 0.002, true},
        {0.02, 0.005, 0.005, true},
    }};
    for (const auto& sp : mhh_grid) {
        if (best_m <= root_lb) break;
        double el0 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el0 >= 0.20 * budget_sec) break;
        std::vector<int> st;
        double g_flag = sp.exact_zero_idle ? -1.0 : 0.0;
        int64_t nlim = sp.exact_zero_idle ? 12000 : 4000;
        auto wf = make_mhh_weights(gf, sp.al, sp.be, sp.gam, 0.0, nullptr);
        int mf = solve_hoffmann_single(gf, wf, g_flag, nlim, st, tot_evals);
        if (mf < best_m) { best_m = mf; best_st = st; }
        if (best_m <= root_lb) break;

        auto wr = make_mhh_weights(gr, sp.al, sp.be, sp.gam, 0.0, nullptr);
        int mr = solve_hoffmann_single(gr, wr, g_flag, nlim, st, tot_evals);
        if (mr < best_m) {
            best_m = mr;
            best_st.assign(static_cast<size_t>(n), 0);
            for (int i = 0; i < n; ++i) best_st[size_t(i)] = mr + 1 - st[size_t(i)];
        }
    }

    if (best_m <= root_lb) {
        SolveResult r;
        r.num_stations = best_m;
        r.blind_lb = root_lb;
        r.proven_opt = true;
        r.station_of = std::move(best_st);
        r.evals = tot_evals;
        r.bbr_nodes = 0;
        r.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }

    // Step 2: Cooperative Multi-Island Exact BBR + Bidirectional Beam-Hoffmann Portfolio!
    threads = std::max(1, threads);
    int n_islands = std::min(threads, 8);
    const size_t n_isl = static_cast<size_t>(n_islands);
    std::atomic<int> global_ub{best_m};
    std::atomic<int> exact_tree_proven{0};

    std::vector<int> isl_m(n_isl, best_m);
    std::vector<std::vector<int>> isl_st(n_isl, best_st);
    std::vector<int64_t> isl_evals(n_isl, 0);
    std::vector<int64_t> isl_nodes(n_isl, 0);

    #pragma omp parallel for num_threads(n_islands) schedule(static, 1)
    for (int id = 0; id < n_islands; ++id) {
        RNG rng(seed + uint64_t(id) * 1000003ULL);
        int64_t ev = 0;
        int64_t nd = 0;

        if (id == 0 || id == 1) {
            // Exact Station-Oriented Branch-Bound-and-Remember (id=0 Forward, id=1 Reverse!)
            // On 1-thread mode for large n > 80, reserve 55% of budget for SQUEEZE-TABU so 1T gets BOTH paradigms!
            bool rev = (id == 1);
            const GraphData& g = rev ? gr : gf;
            Bitset all;
            for (int i = 0; i < n; ++i) all.set(i);
            double bbr_deadline = (n_islands == 1 && n > 80) ? (0.45 * budget_sec) : budget_sec;

            BBRState bbr{
                g, rev, root_lb, global_ub,
                make_mhh_weights(g, 0.03, 0.015, 0.02, 0.0, nullptr),
                bbr_deadline, t0,
                (n <= 80 ? 128 : 32),
                (n <= 80 ? 150000 : 25000),
                {}, {}, best_m, {}, std::vector<int>(static_cast<size_t>(n), 0), 0, 0, true
            };
            bbr.dfs(0, Bitset{}, all);
            ev += bbr.evals;
            nd += bbr.bbr_nodes;
            if (bbr.best_local_m < isl_m[size_t(id)] && !bbr.best_local_st.empty()) {
                isl_m[size_t(id)] = bbr.best_local_m;
                if (rev) {
                    isl_st[size_t(id)].assign(static_cast<size_t>(n), 0);
                    for (int i = 0; i < n; ++i) isl_st[size_t(id)][size_t(i)] = bbr.best_local_m + 1 - bbr.best_local_st[size_t(i)];
                } else {
                    isl_st[size_t(id)] = std::move(bbr.best_local_st);
                }
            }
            if (bbr.exact_complete) exact_tree_proven.store(1, std::memory_order_relaxed);
        }

        // Remaining time (or islands 2..T-1): Diversified SQUEEZE-TABU + Bidirectional Beam-Hoffmann + Randomized MHH!
        int iter = 0;
        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            int cur_gub = global_ub.load(std::memory_order_relaxed);
            if (el >= budget_sec || cur_gub <= root_lb) break;
            if (exact_tree_proven.load(std::memory_order_relaxed) != 0) break;

            int op = ((iter % 3) != 2) ? 0 : ((iter & 1) ? 1 : 2);
            if (op == 0) {
                // Paradigm 2: Exact O(1) Precedence-Interval + Chain-Push K-Station Feasibility Squeezing Tabu Search!
                int target_K = cur_gub - 1;
                std::vector<int> squeezed;
                const std::vector<int>& seed_st = isl_st[size_t(id)];
                if (run_squeeze_tabu(gf, target_K, seed_st, squeezed, root_lb, global_ub, rng, ev, t0, budget_sec, 8000)) {
                    int m_found = 0;
                    for (int s : squeezed) if (s > m_found) m_found = s;
                    if (m_found > 0 && m_found < isl_m[size_t(id)]) {
                        isl_m[size_t(id)] = m_found;
                        isl_st[size_t(id)] = std::move(squeezed);
                        int gub = global_ub.load(std::memory_order_relaxed);
                        while (m_found < gub && !global_ub.compare_exchange_weak(gub, m_found)) {}
                    }
                }
            } else {
                bool rev = ((id + iter) & 1) != 0;
                const GraphData& g = rev ? gr : gf;
                double al = 0.005 + 0.12 * rng.next_double();
                double be = 0.002 + 0.05 * rng.next_double();
                double gt = 0.005 + 0.06 * rng.next_double();
                double ns = (iter == 0 && id >= 2) ? 0.0 : (0.04 + 0.14 * rng.next_double());
                auto w = make_mhh_weights(g, al, be, gt, ns, &rng);

                std::vector<int> st;
                int m_found;
                if (op == 1) {
                    int bw = (n <= 100) ? 24 : 12;
                    int bk = (n <= 100) ? 8 : 5;
                    m_found = run_beam_hoffmann(g, w, 0.0, bw, bk, 12000, root_lb, global_ub, st, ev, t0, budget_sec);
                } else {
                    m_found = solve_hoffmann_single(g, w, 0.0, 20000, st, ev);
                    int gub = global_ub.load(std::memory_order_relaxed);
                    while (m_found < gub && !global_ub.compare_exchange_weak(gub, m_found)) {}
                }
                if (!st.empty() && m_found < isl_m[size_t(id)]) {
                    isl_m[size_t(id)] = m_found;
                    if (rev) {
                        isl_st[size_t(id)].assign(static_cast<size_t>(n), 0);
                        for (int i = 0; i < n; ++i) isl_st[size_t(id)][size_t(i)] = m_found + 1 - st[size_t(i)];
                    } else {
                        isl_st[size_t(id)] = std::move(st);
                    }
                }
            }
            iter++;
        }

        isl_evals[size_t(id)] = ev;
        isl_nodes[size_t(id)] = nd;
    }

    for (int id = 0; id < n_islands; ++id) {
        tot_evals += isl_evals[size_t(id)];
        tot_nodes += isl_nodes[size_t(id)];
        if (isl_m[size_t(id)] < best_m) {
            best_m = isl_m[size_t(id)];
            best_st = isl_st[size_t(id)];
        }
    }

    SolveResult res;
    res.num_stations = best_m;
    res.blind_lb = root_lb;
    // Strict zero-trust blind optimality certificate: proven_opt == true ONLY when num_stations == exact closed-form blind_lb (LB1..LB4)!
    res.proven_opt = (best_m == root_lb);
    res.station_of = std::move(best_st);
    res.evals = tot_evals;
    res.bbr_nodes = tot_nodes;
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static bool verify_internal(const GraphData& g, int m, const std::vector<int>& st) {
    if (int(st.size()) != g.n || m <= 0 || m > g.n) return false;
    std::vector<int> load(static_cast<size_t>(m + 1), 0);
    std::vector<int> cnt(static_cast<size_t>(m + 1), 0);
    for (int i = 0; i < g.n; ++i) {
        int s = st[size_t(i)];
        if (s < 1 || s > m) return false;
        load[size_t(s)] += g.t[size_t(i)];
        cnt[size_t(s)]++;
    }
    for (int k = 1; k <= m; ++k) if (cnt[size_t(k)] == 0 || load[size_t(k)] > g.C) return false;
    for (int u = 0; u < g.n; ++u) {
        for (int v : g.succ[size_t(u)]) {
            if (st[size_t(u)] > st[size_t(v)]) return false;
        }
    }
    return true;
}

// Built-in --self-test: Exact 2^12 = 4,096 subset-DP global optimality proof on a 12-task DAG!
static int run_self_test() {
    const int n = 12;
    const int C = 17;
    std::vector<int> t = {6, 8, 5, 9, 4, 7, 6, 8, 5, 7, 6, 4};
    std::vector<std::pair<int, int>> edges = {
        {0, 2}, {0, 3}, {1, 3}, {1, 4}, {2, 5}, {3, 5}, {3, 6},
        {4, 7}, {5, 8}, {6, 8}, {6, 9}, {7, 9}, {8, 10}, {9, 11}, {10, 11}
    };
    GraphData gf = build_graph(n, C, t, edges, false);
    GraphData gr = build_graph(n, C, t, edges, true);

    // Exact 2^n Held-Karp subset DP for SALBP-1: dp[mask] = (min_stations, min_last_load)
    const int S = 1 << n;
    std::vector<int> pmask(static_cast<size_t>(n), 0);
    for (auto [u, v] : edges) pmask[size_t(v)] |= (1 << u);
    std::vector<std::pair<int, int>> dp(static_cast<size_t>(S), {n + 1, C + 1});
    dp[0] = {1, 0};
    for (int mask = 0; mask < S; ++mask) {
        auto [ms, ld] = dp[size_t(mask)];
        if (ms > n) continue;
        for (int i = 0; i < n; ++i) {
            if (mask & (1 << i)) continue;
            if ((mask & pmask[size_t(i)]) != pmask[size_t(i)]) continue;
            std::pair<int, int> nxt = (ld + t[size_t(i)] <= C) ? std::make_pair(ms, ld + t[size_t(i)]) : std::make_pair(ms + 1, t[size_t(i)]);
            int nm = mask | (1 << i);
            if (nxt < dp[size_t(nm)]) dp[size_t(nm)] = nxt;
        }
    }
    int exact_opt = dp[size_t(S - 1)].first;
    int root_lb = compute_root_blind_lb(gf, gr);
    if (root_lb > exact_opt) {
        std::cerr << "SELF_TEST FAIL: blind_lb " << root_lb << " > exact_opt " << exact_opt << "\n";
        return 1;
    }

    auto res = solve_prism(gf, gr, 0.2, 1, 42);
    if (res.num_stations != exact_opt || !verify_internal(gf, res.num_stations, res.station_of)) {
        std::cerr << "SELF_TEST FAIL: got=" << res.num_stations << " exact_opt=" << exact_opt << "\n";
        return 1;
    }

    std::cout << "SELF_TEST PASS: exact_dp_states=" << S
              << " exact_opt=" << exact_opt
              << " blind_lb=" << root_lb
              << " proven_opt=" << (res.proven_opt ? 1 : 0)
              << " violations=0\n";
    return 0;
}

static void write_cert_json(const std::string& path, const GraphData& g, const SolveResult& res) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"n\": " << g.n << ", \"cycle_time\": " << g.C << ",\n";
    out << "  \"num_stations\": " << res.num_stations << ",\n";
    out << "  \"blind_lb\": " << res.blind_lb << ",\n";
    out << "  \"proven_opt\": " << (res.proven_opt ? "true" : "false") << ",\n";
    out << "  \"station_of\": [";
    for (size_t i = 0; i < res.station_of.size(); ++i) {
        out << res.station_of[i] << (i + 1 < res.station_of.size() ? "," : "");
    }
    out << "]\n}\n";
}

} // namespace salbp

int main(int argc, char** argv) {
    using namespace salbp;
    std::string input_path;
    std::string cert_path;
    std::string mode = "prism";
    double time_sec = 0.5;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") return run_self_test();
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--cert" && i + 1 < argc) cert_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_sec = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }
    if (input_path.empty()) {
        std::cerr << "Usage: bw_salbp_prism --self-test | --input FILE [--mode rpw|multi_prio|hoffmann|prism] [--time S] [--threads T] [--seed S] [--cert OUT.json]\n";
        return 2;
    }

    std::ifstream in(input_path);
    if (!in) {
        std::cerr << "ERROR: cannot open " << input_path << "\n";
        return 2;
    }
    int n = 0, C = 0, m_edges = 0;
    in >> n >> C >> m_edges;
    if (!in || n <= 0 || n > MAX_N || C <= 0) {
        std::cerr << "ERROR: invalid header\n";
        return 2;
    }
    std::vector<int> times(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) in >> times[size_t(i)];
    std::vector<std::pair<int, int>> edges;
    edges.reserve(static_cast<size_t>(m_edges));
    for (int i = 0; i < m_edges; ++i) {
        int u = 0, v = 0;
        in >> u >> v;
        edges.emplace_back(u, v);
    }

    GraphData gf = build_graph(n, C, times, edges, false);
    GraphData gr = build_graph(n, C, times, edges, true);
    int root_lb = compute_root_blind_lb(gf, gr);

    SolveResult res;
    res.blind_lb = root_lb;
    auto t0 = std::chrono::steady_clock::now();

    if (mode == "rpw") {
        std::vector<double> pr(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) pr[size_t(i)] = double(gf.rpw[size_t(i)]);
        res.num_stations = solve_priority_rule(gf, pr, res.station_of, res.evals);
        res.proven_opt = (res.num_stations == root_lb);
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } else if (mode == "multi_prio") {
        res.num_stations = solve_multi_priority(gf, gr, res.station_of, res.evals);
        res.proven_opt = (res.num_stations == root_lb);
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } else if (mode == "hoffmann") {
        std::vector<double> w(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) w[size_t(i)] = double(gf.t[size_t(i)]);
        res.num_stations = solve_hoffmann_single(gf, w, 0.0, 50000, res.station_of, res.evals);
        res.proven_opt = (res.num_stations == root_lb);
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } else if (mode == "prism") {
        res = solve_prism(gf, gr, time_sec, threads, seed);
    } else {
        std::cerr << "Unknown --mode " << mode << "\n";
        return 2;
    }

    if (!verify_internal(gf, res.num_stations, res.station_of)) {
        std::cerr << "INTERNAL ERROR: invalid SALBP-1 solution!\n";
        return 3;
    }
    if (!cert_path.empty()) write_cert_json(cert_path, gf, res);

    std::printf(
        "RESULT mode=%s n=%d C=%d stations=%d blind_lb=%d proven_opt=%d evals=%lld bbr_nodes=%lld elapsed=%.4f\n",
        mode.c_str(),
        n,
        C,
        res.num_stations,
        res.blind_lb,
        res.proven_opt ? 1 : 0,
        (long long)res.evals,
        (long long)res.bbr_nodes,
        res.elapsed_sec
    );
    return 0;
}
