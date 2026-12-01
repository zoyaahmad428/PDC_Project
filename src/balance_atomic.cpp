// balance_atomic.cpp - BalColorAtomic: balance the color-class sizes of an
// existing valid coloring (task A8). Owner: Zoya. Shared memory only (P = 1).
//
// Idea from BalColorTM (Giannoula et al. 2023): with n vertices and C colors
// the ideal class size is b = n / C. Vertices of over-full classes (size > b)
// are moved to the smallest permissible under-full class (size < b). Every
// move is speculated, then validated with the same lock-free TENTATIVE /
// FINAL protocol as ColorAtomic (engine_coloratomic.cpp); see the proposal,
// Section 3 (C2). Written from the paper's description; no code copied.
//
// b is an integer (n / C rounded down). For integer class sizes this is the
// same as the paper's real-valued b: "size > 3.33" and "size > 3" agree.
//
// Class sizes are updated with "reserve, then check" atomics, so the size
// test and the update are one indivisible step:
//   - entering class k: old = size[k]++. If old >= b the class was already
//     full, so give the slot back (size[k]--) and try the next class.
//   - leaving class j:  old = size[j]--. If old <= b the class is no longer
//     over-full, so give it back (size[j]++) and leave v where it is.
// Consequences: an under-full class never grows above b, an over-full class
// never shrinks below b, and no new color is ever used (only classes 0..C-1).
// Since over-full classes only shrink and under-full ones only grow, which
// classes are over-full / under-full is decided ONCE, from the input sizes.
#include <immintrin.h>  // _mm_pause
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "partition.h"
#include "stats.h"

namespace {

// Same color-word states and atomic helpers as engine_coloratomic.cpp.
//   FINAL(k) = k,  TENTATIVE(k) = TENTATIVE_BIT | k.
// (No NONE here: every vertex keeps a color the whole time. A withdrawing
// vertex writes back its old color.)
constexpr std::int32_t TENTATIVE_BIT = 1 << 30;

inline bool is_tentative(std::int32_t x) { return (x & TENTATIVE_BIT) != 0; }
inline std::int32_t color_of(std::int32_t x) { return x & ~TENTATIVE_BIT; }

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

// Class-size counters. These are atomic read-modify-writes, so the counts
// are always exact; they need no ordering (relaxed, OpenMP's default),
// because correctness of the coloring rests on the color words alone.
inline std::int64_t fetch_inc(std::int64_t* p) {
    std::int64_t old;
    #pragma omp atomic capture
    old = (*p)++;
    return old;
}
inline std::int64_t fetch_dec(std::int64_t* p) {
    std::int64_t old;
    #pragma omp atomic capture
    old = (*p)--;
    return old;
}
inline void atomic_inc(std::int64_t* p) {
    #pragma omp atomic
    (*p)++;
}
inline void atomic_dec(std::int64_t* p) {
    #pragma omp atomic
    (*p)--;
}
inline std::int64_t read_size(const std::int64_t* p) {
    std::int64_t x;
    #pragma omp atomic read relaxed
    x = *p;
    return x;
}

struct Counters {
    std::int64_t retries = 0, waits = 0, critical_total = 0;
};

// Balances the vertices [begin, end): the static block of this thread.
// All inputs are parameters (plain locals) so the compiler keeps them in
// registers (see engine_coloratomic.cpp).
Counters balance_block(const LocalPart& part, std::int32_t* c, std::int64_t* size,
                       const std::vector<char>& overfull, const std::vector<std::int32_t>& underfull,
                       std::int64_t b, std::uint32_t begin, std::uint32_t end, std::int32_t C) {
    const std::uint64_t* offsets = part.offsets.data();
    const std::uint32_t* nbr_slot = part.nbr_slot.data();
    Counters cnt;

    // Stamp-based forbidden array (see greedy.cpp), one entry per color.
    std::vector<std::uint32_t> forbidden(static_cast<std::size_t>(C), 0);
    std::uint32_t stamp = 0;
    std::vector<std::uint32_t> critical;

    for (std::uint32_t v = begin; v < end; ++v) {
        // Only this thread ever changes v, so a plain read of v is current.
        const std::int32_t j = c[v];
        if (!overfull[j]) continue;  // only vertices of over-full classes move

        // Reserve v's departure from j (see top of file).
        if (fetch_dec(&size[j]) <= b) { atomic_inc(&size[j]); continue; }

        bool moved = false;
        for (;;) {  // one iteration per attempt; eager retry on conflict
            // ---- 1. Speculate: neighbour colors (FINAL or TENTATIVE) are forbidden ----
            ++stamp;
            critical.clear();
            for (std::uint64_t e = offsets[v]; e < offsets[v + 1]; ++e) {
                const std::uint32_t u = nbr_slot[e];  // P = 1: slot == vertex id
                const std::int32_t x = load_relaxed(&c[u]);
                forbidden[color_of(x)] = stamp;
                // Critical = owned by another thread AND may still change:
                // it is TENTATIVE right now, or it sits in an over-full class
                // (so its thread may still move it). A vertex in any other
                // class is FINAL for good: under-full classes only receive.
                if ((u < begin || u >= end) && (is_tentative(x) || overfull[x]))
                    critical.push_back(u);
            }
            cnt.critical_total += static_cast<std::int64_t>(critical.size());

            // ---- 2. Pick the smallest permissible under-full class with room ----
            std::int32_t k = -1;
            for (std::int32_t cand : underfull) {
                if (forbidden[cand] == stamp) continue;          // a neighbour has it
                if (read_size(&size[cand]) >= b) continue;       // cheap pre-check
                if (fetch_inc(&size[cand]) >= b) { atomic_dec(&size[cand]); continue; }
                k = cand;  // slot in class k reserved
                break;
            }
            if (k < 0) break;  // nowhere to go: v stays in j

            // ---- 3. Publish and validate, exactly as in ColorAtomic ----
            if (critical.empty()) {
                // No neighbour can change: move directly. relaxed is enough
                // (as in ColorAtomic): every other-thread neighbour is in a
                // class that never changes, so none of them will ever move,
                // and so none will ever validate against v's word.
                store_relaxed(&c[v], k);
                moved = true;
                break;
            }
            store_seq_cst(&c[v], TENTATIVE_BIT | k);  // publish intent BEFORE reading neighbours
            bool withdraw = false;
            for (std::uint32_t u : critical) {
                std::int32_t x = load_seq_cst(&c[u]);
                if (x == (TENTATIVE_BIT | k) && u > v) {  // larger id: wait for it to decide
                    ++cnt.waits;
                    do {
                        _mm_pause();
                        x = load_seq_cst(&c[u]);
                    } while (x == (TENTATIVE_BIT | k));
                }
                if (x == k) { withdraw = true; break; }                              // u moved into k first
                if (x == (TENTATIVE_BIT | k) && u < v) { withdraw = true; break; }  // smaller id wins
            }
            if (!withdraw) {
                store_seq_cst(&c[v], k);  // FINAL(k): the move is done
                moved = true;
                break;
            }
            // ---- 4. Withdraw: back to the old color, free the slot, retry now ----
            store_seq_cst(&c[v], j);
            atomic_dec(&size[k]);
            ++cnt.retries;
        }
        if (!moved) atomic_inc(&size[j]);  // cancel the departure reservation
    }
    return cnt;
}

}  // namespace

void balance_coloratomic(const LocalPart& part, std::vector<std::int32_t>& colors, int threads,
                         Stats& stats) {
    if (part.nprocs != 1) throw std::runtime_error("balance_coloratomic: shared memory only (P = 1)");
    const std::uint32_t n = part.n_local;
    if (n == 0) return;
    std::int32_t* const c = colors.data();

    // Number of colors C = max color + 1, and the size of every class.
    std::int32_t max_color = -1;
    #pragma omp parallel for num_threads(threads) reduction(max : max_color)
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(n); ++v) max_color = std::max(max_color, c[v]);
    const std::int32_t C = max_color + 1;
    if (C <= 0) throw std::runtime_error("balance_coloratomic: input is not colored");

    std::vector<std::int64_t> size_vec(static_cast<std::size_t>(C), 0);
    std::int64_t* size = size_vec.data();
    #pragma omp parallel for num_threads(threads) reduction(+ : size[:C])
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(n); ++v) size[c[v]]++;

    const std::int64_t b = static_cast<std::int64_t>(n) / C;
    std::vector<char> overfull(static_cast<std::size_t>(C), 0);
    std::vector<std::int32_t> underfull;  // ascending, so we try the smallest first
    for (std::int32_t k = 0; k < C; ++k) {
        if (size[k] > b) overfull[k] = 1;
        else if (size[k] < b) underfull.push_back(k);
    }

    std::int64_t retries = 0, waits = 0, critical_total = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : retries, waits, critical_total)
    {
        // Static block of vertex ids per thread, as in ColorAtomic.
        const int T = omp_get_num_threads();
        const int t = omp_get_thread_num();
        const std::uint32_t begin = static_cast<std::uint32_t>(std::uint64_t(n) * t / T);
        const std::uint32_t end = static_cast<std::uint32_t>(std::uint64_t(n) * (t + 1) / T);
        const Counters cnt = balance_block(part, c, size, overfull, underfull, b, begin, end, C);
        retries += cnt.retries;
        waits += cnt.waits;
        critical_total += cnt.critical_total;
    }
    stats.retries += retries;
    stats.waits += waits;
    stats.critical_total += critical_total;
}
