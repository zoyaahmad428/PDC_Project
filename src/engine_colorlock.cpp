// engine_colorlock.cpp - ColorLock local engine (task B6). Owner: Member 2.
//
// ColorLock is the paper's lock-based speculative coloring (Giannoula et al.
// 2023), used as a baseline against our lock-free ColorAtomic. Same eager
// speculate-validate-retry shape as ColorAtomic, but instead of the atomic
// TENTATIVE/FINAL + wait protocol it takes an omp_lock_t on the vertex and
// its "critical" neighbours. Written from the algorithm description; no code
// copied.
//
// Invariant that makes it correct: a vertex's color in the array is written
// exactly once, when it becomes FINAL. A vertex never publishes a tentative
// color it might take back (a retry happens BEFORE anything is written). So
// any color >= 0 that a thread reads is final and will not change.
//
// For vertex v (in this thread's static block) we loop until v is colored:
//   1. Speculate (no locks): read the neighbours' colors, first-fit the
//      smallest free color k. The CRITICAL set is the neighbours that are
//      still uncolored AND owned by another thread, i.e. the only ones that
//      could take a color at the same time as v and clash.
//   2. If the critical set is empty, nobody can race with v: write k and stop.
//      (Always the case at T = 1, so T = 1 reproduces Greedy exactly.)
//   3. Otherwise lock v and every critical neighbour, in INCREASING global
//      vertex id (every thread uses the same order, so there is no deadlock).
//   4. Validate: with the locks held, a locked neighbour cannot color itself,
//      so re-read the critical neighbours. If one has taken color k, release
//      the locks and retry (eager). Otherwise write k, then release.
//
// waits counts WAIT EPISODES (one per lock we could not take immediately),
// not spin iterations, to match ColorAtomic's counter (Zoya's note).
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <vector>

// Like Zoya's greedy.cpp / engine_coloratomic.cpp, an engine source includes
// only the data headers and defines its function directly; the matching
// declaration lives in engines.h, which the driver and CLI include.
#include "partition.h"
#include "stats.h"

namespace {

// The color array is read by other threads while we write it, so local-slot
// accesses go through relaxed atomics (a wrong speculative read is caught by
// the validate step). Same helpers as ColorAtomic / IterSolve.
inline std::int32_t load_relaxed(const std::int32_t* p) {
    std::int32_t x;
    #pragma omp atomic read relaxed
    x = *p;
    return x;
}
inline void store_relaxed(std::int32_t* p, std::int32_t x) {
    #pragma omp atomic write relaxed
    *p = x;
}

}  // namespace

void color_colorlock(const LocalPart& part, std::vector<std::int32_t>& colors,
                     const std::vector<std::uint32_t>& to_color, int threads,
                     Stats& stats) {
    const std::size_t len = to_color.size();
    if (len == 0) return;

    std::int32_t* const c = colors.data();
    const std::uint32_t lo = part.lo;
    const std::uint32_t n_local = part.n_local;
    const std::uint64_t* const offsets = part.offsets.data();
    const std::uint32_t* const nbr_slot = part.nbr_slot.data();

    // Is to_color exactly lo, lo+1, ..., hi-1? Then "owned by another thread"
    // is just "outside my static block" (a slot range), with no owner[] read -
    // the common case (first round, and always at P = 1). Otherwise we need
    // owner[slot] = the thread coloring that slot, or -1.
    bool all = (len == n_local);
    for (std::size_t p = 0; all && p < len; ++p) all = (to_color[p] == lo + p);
    std::vector<std::int32_t> owner(all ? 0 : n_local);

    // Forbidden-array size: v needs at most colors 0..deg(v) (see greedy.cpp).
    std::uint32_t max_deg = 0;
    for (std::uint32_t v : to_color) max_deg = std::max(max_deg, part.degree(v));

    // One lock per LOCAL vertex, guarding the right to finalize its color.
    std::vector<omp_lock_t> lock(n_local);
    for (std::uint32_t i = 0; i < n_local; ++i) omp_init_lock(&lock[i]);

    std::int64_t retries = 0, waits = 0, critical_total = 0;

    #pragma omp parallel num_threads(threads) reduction(+ : retries, waits, critical_total)
    {
        const int T = omp_get_num_threads();
        const int t = omp_get_thread_num();
        const std::size_t begin = len * t / T;
        const std::size_t end = len * (t + 1) / T;

        // Setup: mark ownership (subset case) and clear the colors we will set,
        // so a color left over from a previous round cannot block a neighbour.
        if (!all) {
            #pragma omp for schedule(static)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(n_local); ++i) owner[i] = -1;
        }
        for (std::size_t p = begin; p < end; ++p) {
            if (!all) owner[to_color[p] - lo] = t;
            c[to_color[p] - lo] = -1;
        }
        #pragma omp barrier  // everyone finished setup before any speculate

        // Per-thread scratch.
        std::vector<std::uint32_t> forbidden(static_cast<std::size_t>(max_deg) + 1, 0);
        std::uint32_t stamp = 0;
        std::vector<std::uint32_t> critical;  // slots of critical neighbours
        std::vector<std::uint32_t> locklist;  // slots to lock, ascending

        for (std::size_t p = begin; p < end; ++p) {
            const std::uint32_t v = to_color[p] - lo;  // local slot of v
            const std::uint32_t deg =
                static_cast<std::uint32_t>(offsets[v + 1] - offsets[v]);

            for (;;) {  // one iteration per attempt; retry = eager
                // ---- 1. Speculate: forbidden colors + critical set ----
                ++stamp;
                critical.clear();
                for (std::uint64_t e = offsets[v]; e < offsets[v + 1]; ++e) {
                    const std::uint32_t s = nbr_slot[e];
                    if (s >= n_local) {              // ghost: read-only, final
                        const std::int32_t g = c[s];
                        if (g >= 0 && static_cast<std::uint32_t>(g) <= deg) forbidden[g] = stamp;
                        continue;
                    }
                    const std::int32_t x = load_relaxed(&c[s]);
                    if (x >= 0) {                    // colored == FINAL: forbid it
                        if (static_cast<std::uint32_t>(x) <= deg) forbidden[x] = stamp;
                    } else {                         // uncolored: critical if another thread owns it
                        const bool other = all ? (s < begin || s >= end)
                                               : (owner[s] >= 0 && owner[s] != t);
                        if (other) critical.push_back(s);
                    }
                }
                std::int32_t k = 0;
                while (forbidden[k] == stamp) ++k;   // first fit
                critical_total += static_cast<std::int64_t>(critical.size());

                // ---- 2. No one can race with v: take k directly ----
                if (critical.empty()) {
                    store_relaxed(&c[v], k);
                    break;
                }

                // ---- 3. Lock v and the critical neighbours, ascending id ----
                // Local slots order the same way as global ids (global = lo+slot),
                // so sorting the slots gives the global-id order. The common
                // order across all threads is what prevents deadlock.
                locklist.clear();
                locklist.push_back(v);
                for (std::uint32_t s : critical) locklist.push_back(s);
                std::sort(locklist.begin(), locklist.end());
                for (std::uint32_t s : locklist) {
                    if (!omp_test_lock(&lock[s])) {  // held by someone else: one wait episode
                        ++waits;
                        omp_set_lock(&lock[s]);      // block until we get it
                    }
                }

                // ---- 4. Validate under the locks ----
                // Each critical neighbour is now locked by us, so it cannot
                // color itself; if it already took k (before we locked it), k is
                // no longer free and we must retry.
                bool ok = true;
                for (std::uint32_t s : critical) {
                    if (load_relaxed(&c[s]) == k) { ok = false; break; }
                }
                if (ok) store_relaxed(&c[v], k);     // FINAL(k)

                for (std::uint32_t s : locklist) omp_unset_lock(&lock[s]);

                if (ok) break;
                ++retries;                           // eager retry
            }
        }
    }  // implicit barrier: every vertex in to_color is colored here

    for (std::uint32_t i = 0; i < n_local; ++i) omp_destroy_lock(&lock[i]);

    stats.retries += retries;
    stats.waits += waits;
    stats.critical_total += critical_total;
}
