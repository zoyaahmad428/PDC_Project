// engine_itersolve.cpp - IterSolve local engine (task B5). Owner: Member 2.
//
// IterSolve is the iterative, speculative parallel coloring of Boman et al.
// 2005 (the distributed scheme the paper also uses as a baseline). The idea:
// color every vertex at once without synchronizing, then fix the few edges
// that came out wrong, and repeat until none are wrong. Written from the
// algorithm description, not copied from any source.
//
// One call colors the vertices in `to_color` (the uncolored local vertices of
// this distributed round). Internally it runs its OWN rounds, each two
// barrier-separated phases:
//
//   Phase 1 (speculate): every still-active vertex picks, in parallel, the
//     smallest color not used by any neighbour it can see right now. It reads
//     neighbours' colors with no locks, so two adjacent active vertices may
//     grab the same color.
//
//   Phase 2 (detect): look at every active vertex. If a neighbour that was
//     also colored this round has the SAME color, the vertex with the LARGER
//     id is the loser and stays active for the next round; the smaller-id one
//     keeps its color and becomes final. (Same "larger id recolors" rule the
//     MPI driver uses across ranks, so the two layers behave the same way.)
//
// The set of active vertices shrinks every round: the smallest-id active
// vertex can never be a loser (it has no smaller-id neighbour to lose to), so
// it is finalized each round. Therefore the loop always terminates.
//
// Already-colored neighbours - ghosts (read-only copies from other ranks) and
// local vertices finalized in an earlier distributed round - are simply
// forbidden in Phase 1, so a vertex never conflicts with them and they are
// never recolored here. Cross-rank conflicts are the driver's job (B4).
//
// IterSolve has no locks and no spin-waits, so it reports retries (how many
// times a vertex had to be recolored) but leaves waits and critical_total 0.
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "engines.h"

namespace {

// The shared color array is read and written by different threads during
// Phase 1 (one thread colors v while another reads v as its neighbour), so
// every access to a LOCAL slot goes through an atomic. Relaxed ordering is
// enough: we never rely on *when* a speculative read happens - any wrong
// color it leads to is caught in Phase 2, which runs after a barrier and so
// sees all of Phase 1's writes. (Same approach as Zoya's ColorAtomic.)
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

void color_itersolve(const LocalPart& part, std::vector<std::int32_t>& colors,
                     const std::vector<std::uint32_t>& to_color, int threads,
                     Stats& stats) {
    const std::size_t len = to_color.size();
    if (len == 0) return;

    std::int32_t* const c = colors.data();
    const std::uint32_t lo = part.lo;
    const std::uint32_t n_local = part.n_local;
    const std::uint64_t* const offsets = part.offsets.data();
    const std::uint32_t* const nbr_slot = part.nbr_slot.data();

    // A vertex of degree d sees at most d colours, so colours 0..d are enough
    // and the forbidden array only needs max_deg + 1 entries (see greedy.cpp).
    std::uint32_t max_deg = 0;
    for (std::uint32_t v : to_color) max_deg = std::max(max_deg, part.degree(v));

    // `work` holds the slots of the vertices still being coloured; it shrinks
    // as vertices finalize. active[s] = 1 while slot s is in `work` this round
    // (so Phase 2 can tell "coloured this round" from "finalized earlier").
    // next_loser[s] = 1 if slot s must be recoloured next round.
    std::vector<std::uint32_t> work(len);
    for (std::size_t i = 0; i < len; ++i) work[i] = to_color[i] - lo;
    std::size_t cur_len = len;
    std::vector<std::uint8_t> active(n_local, 0);
    std::vector<std::uint8_t> next_loser(n_local, 0);

    std::int64_t retries = 0;

    #pragma omp parallel num_threads(threads) reduction(+ : retries)
    {
        // Per-thread first-fit scratch (stamp trick, see greedy.cpp).
        std::vector<std::uint32_t> forbidden(static_cast<std::size_t>(max_deg) + 1, 0);
        std::uint32_t stamp = 0;

        // Setup: clear the colours of all vertices to colour (so a colour left
        // over from a previous distributed round cannot block a neighbour) and
        // mark them active.
        #pragma omp for schedule(static)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(len); ++i) {
            store_relaxed(&c[work[i]], -1);
            active[work[i]] = 1;
        }
        // (implicit barrier at the end of the omp for)

        for (;;) {
            // ---- Phase 1: speculatively colour every active vertex ----
            #pragma omp for schedule(dynamic, 64)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(cur_len); ++i) {
                const std::uint32_t v = work[i];  // local slot
                const std::uint32_t deg =
                    static_cast<std::uint32_t>(offsets[v + 1] - offsets[v]);
                ++stamp;
                for (std::uint64_t e = offsets[v]; e < offsets[v + 1]; ++e) {
                    const std::uint32_t s = nbr_slot[e];
                    // Local neighbour: read atomically (may be written now).
                    // Ghost neighbour: read-only, a plain read is fine.
                    const std::int32_t x = (s < n_local) ? load_relaxed(&c[s]) : c[s];
                    if (x >= 0 && static_cast<std::uint32_t>(x) <= deg) forbidden[x] = stamp;
                }
                std::int32_t k = 0;
                while (forbidden[k] == stamp) ++k;  // first fit
                store_relaxed(&c[v], k);
            }
            // (barrier: every active vertex now has its speculative colour)

            // ---- Phase 2: find the losers (larger-id endpoint of a same-
            //      colour edge between two vertices coloured this round) ----
            #pragma omp for schedule(dynamic, 64)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(cur_len); ++i) {
                const std::uint32_t v = work[i];
                const std::int32_t cv = load_relaxed(&c[v]);
                bool loser = false;
                for (std::uint64_t e = offsets[v]; e < offsets[v + 1]; ++e) {
                    const std::uint32_t s = nbr_slot[e];
                    // Only a smaller-id neighbour that is also active this round
                    // and shares our colour makes us the loser (we have the
                    // larger id). Larger-id neighbours lose to us instead.
                    if (s < n_local && s < v && active[s] && load_relaxed(&c[s]) == cv) {
                        loser = true;
                        break;
                    }
                }
                next_loser[v] = loser ? 1 : 0;
                if (loser) ++retries;  // this vertex will be recoloured
            }
            // (barrier: next_loser is fully written before we rebuild work)

            // ---- Rebuild the active set: keep losers, finalize the rest ----
            #pragma omp single
            {
                std::size_t w = 0;
                for (std::size_t i = 0; i < cur_len; ++i) {
                    const std::uint32_t v = work[i];
                    if (next_loser[v]) {
                        work[w++] = v;      // still active next round
                    } else {
                        active[v] = 0;      // finalized
                    }
                }
                cur_len = w;
            }
            // (barrier at the end of the single: all threads see the new cur_len)

            if (cur_len == 0) break;  // same value for every thread -> all exit
        }
    }

    stats.retries += retries;
    // waits and critical_total stay 0: IterSolve has no locks or spin-waits.
}
