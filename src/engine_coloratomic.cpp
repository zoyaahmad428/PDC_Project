// engine_coloratomic.cpp - ColorAtomic local engine (task A6). Owner: Zoya.
//
// Our contribution: the eager speculative coloring of ColorTM (Giannoula et
// al. 2023, paper Fig. 13), with the Intel TSX transaction replaced by a
// lock-free TENTATIVE / FINAL protocol built from OpenMP seq_cst atomics.
// Design and correctness argument: docs/milestone2/Proposal_Paper17.pdf,
// Section 3 (C1). Written from the paper's description; no code copied.
//
// Local engine contract (WORKPLAN Section 3): color exactly the vertices in
// to_color so that no two local vertices conflict and no vertex conflicts
// with an already-colored ghost. Ghost slots are only read. When this
// function returns, every color is a plain color id or -1: TENTATIVE bits
// never leave the engine.
//
// Compile with -DBROKEN_NO_WAIT to get a deliberately WRONG version that
// skips the "u > v holds TENTATIVE(k): wait" rule. It exists only so that
// the stress tests (task B12) can prove they detect wrong colorings.
#include <immintrin.h>  // _mm_pause
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "partition.h"
#include "stats.h"

namespace {

// ---- Color word states (one int32 per vertex) ----
//   NONE          -1                 uncolored
//   TENTATIVE(k)  TENTATIVE_BIT | k  v announced it wants k, not yet checked
//   FINAL(k)      k                  k is v's color for good
// Colors are at most the maximum degree, far below 2^30, so bit 30 is free
// and every non-NONE word stays non-negative.
constexpr std::int32_t NONE = -1;
constexpr std::int32_t TENTATIVE_BIT = 1 << 30;

inline bool is_tentative(std::int32_t x) { return x >= 0 && (x & TENTATIVE_BIT); }
inline std::int32_t color_of(std::int32_t x) { return x & ~TENTATIVE_BIT; }  // x >= 0

// Atomic accesses on the shared color array. OpenMP atomics work on plain
// ints, so the array stays a std::vector<int32_t> that the driver owns.
//
// relaxed: no ordering, just a whole-word read/write that is not a data
//   race. On x86 it compiles to an ordinary mov, so it costs nothing.
// seq_cst: all seq_cst accesses of all threads appear in ONE global order
//   that every thread agrees on. On x86 the seq_cst store becomes an xchg,
//   which also drains the store buffer before the following loads.
inline std::int32_t load_relaxed(const std::int32_t* p) {
    std::int32_t x;
    #pragma omp atomic read relaxed
    x = *p;
    return x;
}
inline std::int32_t load_seq_cst(const std::int32_t* p) {
    std::int32_t x;
    #pragma omp atomic read seq_cst
    x = *p;
    return x;
}
inline void store_relaxed(std::int32_t* p, std::int32_t x) {
    #pragma omp atomic write relaxed
    *p = x;
}
inline void store_seq_cst(std::int32_t* p, std::int32_t x) {
    #pragma omp atomic write seq_cst
    *p = x;
}

struct Counters {
    std::int64_t retries = 0, waits = 0, critical_total = 0;
};

// Colors the vertices to_color[begin, end): the static block of thread t.
//
// "Is local slot s being colored by another thread right now?" (needed for
// the critical set) is answered in one of two ways, chosen by ALL:
//   ALL = true:  to_color is exactly lo, lo+1, ..., hi-1 (the first round,
//                and every call at P = 1). Slot = position, so my block is
//                the slot range [begin, end) and the test is "s outside my
//                range": the paper's static-block definition, no memory read.
//   ALL = false: to_color is an arbitrary subset (later rounds). owner[s] is
//                the thread coloring s, or -1 if s is not being colored.
// ALL is a template parameter so that the compiler makes two copies of this
// function and the choice costs nothing inside the neighbour loop.
//
// All values are passed as parameters (plain locals) on purpose: the compiler
// can keep them in registers. Shared variables of an OpenMP region would be
// re-loaded after every store to forbidden[].
template <bool ALL>
Counters color_block(const LocalPart& part, std::int32_t* c, const std::uint32_t* to_color,
                     std::size_t begin, std::size_t end, const std::int32_t* owner, int t,
                     std::uint32_t max_deg) {
    const std::uint32_t lo = part.lo;
    const std::uint32_t n_local = part.n_local;
    const std::uint64_t* offsets = part.offsets.data();
    const std::uint32_t* nbr_slot = part.nbr_slot.data();
    Counters cnt;

    // Per-thread scratch: forbidden colors (stamp trick, see greedy.cpp)
    // and the critical set, stored as color-array slots.
    std::vector<std::uint32_t> forbidden(static_cast<std::size_t>(max_deg) + 1, 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> critical;
    critical.reserve(max_deg);

    for (std::size_t p = begin; p < end; ++p) {
        const std::uint32_t v = to_color[p] - lo;  // local index = slot of v
        const std::uint32_t deg = static_cast<std::uint32_t>(offsets[v + 1] - offsets[v]);

        for (;;) {  // one iteration per attempt; "continue" = eager retry
            // ---- 1. Speculate: read neighbour colors, no synchronization ----
            ++stamp;
            critical.clear();
            for (std::uint64_t e = offsets[v]; e < offsets[v + 1]; ++e) {
                const std::uint32_t s = nbr_slot[e];
                if (s >= n_local) {
                    // Ghost: a read-only copy from another rank, nobody writes
                    // it during this call. A colored ghost is forbidden; it is
                    // never critical (cross-rank conflicts are the driver's job).
                    const std::int32_t g = c[s];
                    if (g >= 0 && static_cast<std::uint32_t>(g) <= deg) forbidden[g] = stamp;
                    continue;
                }
                const std::int32_t x = load_relaxed(&c[s]);
                if (x >= 0) {
                    // FINAL or TENTATIVE: either way, avoid that color.
                    const std::int32_t k = color_of(x);
                    if (static_cast<std::uint32_t>(k) <= deg) forbidden[k] = stamp;
                }
                // Critical = not FINAL yet (NONE or TENTATIVE) AND being colored
                // by another thread right now. A FINAL color never changes, and
                // a vertex of my own thread cannot change while I work on v, so
                // neither can race with v.
                if (x == NONE || is_tentative(x)) {
                    const bool other = ALL ? (s < begin || s >= end)
                                           : (owner[s] >= 0 && owner[s] != t);
                    if (other) critical.push_back(s);
                }
            }
            std::int32_t k = 0;
            while (forbidden[k] == stamp) ++k;  // first fit
            cnt.critical_total += static_cast<std::int64_t>(critical.size());

            // ---- 2. Nothing can race with v: take k directly ----
            // (Always the case with T = 1, which is then exactly Greedy.)
            // relaxed is enough: every other-thread neighbour was FINAL, so
            // none of them will ever look at v's word again.
            if (critical.empty()) {
                store_relaxed(&c[v], k);
                break;
            }

            // ---- 3. Publish intent, then validate ----
            // The seq_cst store must come BEFORE the seq_cst loads below. If v
            // and a critical neighbour u both want k, each writes its own word
            // and then reads the other's. In the one global seq_cst order one
            // of the two writes comes first, so at least one of them is
            // guaranteed to SEE the other's TENTATIVE(k) (the pattern of
            // Dekker's algorithm). With weaker ordering, x86 store buffers
            // could let both reads miss both writes, and both would keep k.
            store_seq_cst(&c[v], TENTATIVE_BIT | k);

            bool withdraw = false;
            for (std::uint32_t u : critical) {
                std::int32_t x = load_seq_cst(&c[u]);
#ifndef BROKEN_NO_WAIT
                // u > v holds TENTATIVE(k): v has priority (smaller id wins),
                // but u may not have seen v's TENTATIVE(k) yet. Wait until u
                // decides: u either sees v and withdraws, or finalizes k, which
                // v then sees below and withdraws. No deadlock: a vertex only
                // waits for LARGER ids, so a chain of waits is strictly
                // increasing and must end at a vertex that is not waiting.
                if (x == (TENTATIVE_BIT | k) && u > v) {
                    ++cnt.waits;
                    do {
                        _mm_pause();  // tell the core we are spinning
                        x = load_seq_cst(&c[u]);
                    } while (x == (TENTATIVE_BIT | k));
                }
#endif
                if (x == k) { withdraw = true; break; }  // FINAL(k): u owns k
                if (x == (TENTATIVE_BIT | k) && u < v) { withdraw = true; break; }  // smaller id wins
                // Anything else (NONE, another color, or, in the broken build
                // only, TENTATIVE(k) with u > v): no conflict seen, next u.
            }

            if (!withdraw) {
                store_seq_cst(&c[v], k);  // FINAL(k)
                break;
            }
            // ---- 4. Withdraw and retry v immediately (eager) ----
            // Its neighbours' colors are still in this core's cache. k is now
            // forbidden by the neighbour that beat us, so the next attempt
            // usually picks another color.
            store_seq_cst(&c[v], NONE);
            ++cnt.retries;
        }
    }
    return cnt;
}

}  // namespace

void color_coloratomic(const LocalPart& part, std::vector<std::int32_t>& colors,
                       const std::vector<std::uint32_t>& to_color, int threads,
                       Stats& stats) {
    std::int32_t* const c = colors.data();
    const std::uint32_t lo = part.lo;
    const std::size_t len = to_color.size();

    // The "all" fast path (see color_block). Measured on a 30M-edge test graph
    // at T = 1: reading owner[] for every neighbour made this case about 3x
    // slower than Greedy, so we avoid owner[] whenever we can.
    bool all = (len == part.n_local);
    for (std::size_t p = 0; all && p < len; ++p) all = (to_color[p] == lo + p);
    std::vector<std::int32_t> owner(all ? 0 : part.n_local);

    // Forbidden-array size: v needs at most colors 0..deg(v) (see greedy.cpp).
    std::uint32_t max_deg = 0;
    for (std::uint32_t v : to_color) max_deg = std::max(max_deg, part.degree(v));

    std::int64_t retries = 0, waits = 0, critical_total = 0;

    #pragma omp parallel num_threads(threads) reduction(+ : retries, waits, critical_total)
    {
        const int T = omp_get_num_threads();  // may be fewer than requested
        const int t = omp_get_thread_num();

        // Static block per thread, as in the paper: thread t colors
        // to_color[begin, end). Being a static split, it is also what makes
        // "owned by another thread" well defined for the critical set.
        const std::size_t begin = len * t / T;
        const std::size_t end = len * (t + 1) / T;

        // Setup, phase 1 (subset case only): nobody owns anything yet.
        if (!all) {
            #pragma omp for schedule(static)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(part.n_local); ++i) owner[i] = -1;
            // (implicit barrier; every thread takes this branch or none does)
        }

        // Setup, phase 2: claim my vertices and clear their old colors, so an
        // old color from a previous round cannot block a neighbour.
        for (std::size_t p = begin; p < end; ++p) {
            if (!all) owner[to_color[p] - lo] = t;
            c[to_color[p] - lo] = NONE;
        }
        // Everyone must finish setup before anyone reads owner[] or colors.
        #pragma omp barrier

        const Counters cnt =
            all ? color_block<true>(part, c, to_color.data(), begin, end, owner.data(), t, max_deg)
                : color_block<false>(part, c, to_color.data(), begin, end, owner.data(), t, max_deg);
        retries += cnt.retries;
        waits += cnt.waits;
        critical_total += cnt.critical_total;
    }  // implicit barrier: every vertex in to_color is FINAL here

    stats.retries += retries;
    stats.waits += waits;
    stats.critical_total += critical_total;
}
