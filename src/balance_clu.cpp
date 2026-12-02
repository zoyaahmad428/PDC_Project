// balance_clu.cpp - CLU color-class balancing baseline (task B8). Owner: Member 2.
//
// CLU rebalances an EXISTING valid coloring so the color classes are closer to
// equal size, WITHOUT adding any new color. It is the baseline we compare
// against Zoya's BalColorAtomic. Shared-memory only (P = 1); runs at
// T = 1, 2, 4, 8. Written from the description in WORKPLAN.md (task B8); no
// code copied.
//
// Target size b = ceil(n / K) for K colors: every class should end up <= b.
// We process the OVER-full classes (size > b) one at a time, moving their
// excess vertices into UNDER-full classes (size < b) where they fit.
//
// Why this parallelizes safely with no locks:
//   A color class is an INDEPENDENT SET, so the vertices we move out of one
//   class in a given step are mutually non-adjacent, and every neighbour of a
//   moved vertex lives in a DIFFERENT class and does not move in this step
//   (we move one class at a time). So:
//     * moved vertices can never conflict with each other (no edge between
//       them), and
//     * a vertex v only takes a color none of its (stable) neighbours use.
//   The one remaining hazard is two threads over-filling the same target
//   class; atomic capacity counters prevent that. So colors[] is written
//   race-free (each vertex by one thread; neighbours are only read and never
//   change during the step) and no color ever needs a lock.
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "partition.h"
#include "stats.h"

namespace {

// Atomically take one unit from *counter if it is still > 0. Returns true if a
// slot was reserved, false if the counter was already empty (and is restored).
inline bool reserve_slot(int* counter) {
    int old;
    #pragma omp atomic capture
    { old = *counter; *counter -= 1; }
    if (old > 0) return true;
    #pragma omp atomic
    *counter += 1;  // we over-decremented past 0; put it back
    return false;
}

}  // namespace

void balance_clu(const LocalPart& part, std::vector<std::int32_t>& colors,
                 int threads, Stats& /*stats*/) {
    if (part.nprocs != 1)
        throw std::runtime_error("balance_clu: shared-memory only (P = 1)");
    const std::uint32_t n = part.n_local;
    if (n == 0) return;

    const std::uint64_t* const off = part.offsets.data();
    const std::uint32_t* const nbr = part.nbr_slot.data();  // at P=1 every slot is local
    std::int32_t* const c = colors.data();

    // Number of colors and current class sizes.
    std::int32_t K = 0;
    for (std::uint32_t v = 0; v < n; ++v) K = std::max(K, c[v] + 1);
    if (K <= 1) return;  // a single color: nothing to balance
    std::vector<std::int64_t> sizes(K, 0);
    for (std::uint32_t v = 0; v < n; ++v)
        if (c[v] >= 0) ++sizes[c[v]];

    const std::int64_t b = (static_cast<std::int64_t>(n) + K - 1) / K;  // ceil(n/K)

    // Process the over-full classes one at a time.
    for (std::int32_t cls = 0; cls < K; ++cls) {
        if (sizes[cls] <= b) continue;

        // Reservable remaining capacity of every other class (0 for over-full
        // classes and for cls itself). out_budget = how many vertices cls may
        // give up before it reaches b.
        std::vector<int> cap(K), cap0(K);
        for (std::int32_t x = 0; x < K; ++x)
            cap[x] = (x == cls) ? 0
                                : static_cast<int>(std::max<std::int64_t>(0, b - sizes[x]));
        cap0 = cap;
        int out_budget = static_cast<int>(sizes[cls] - b);

        #pragma omp parallel num_threads(threads)
        {
            // Per-thread forbidden-color marker (stamp trick, see greedy.cpp).
            std::vector<std::uint32_t> forbidden(K, 0);
            std::uint32_t stamp = 0;

            #pragma omp for schedule(dynamic, 256)
            for (std::int64_t v = 0; v < static_cast<std::int64_t>(n); ++v) {
                if (c[v] != cls) continue;                 // only this class moves now
                if (!reserve_slot(&out_budget)) continue;  // cls has given up enough

                // Colors used by v's (stable) neighbours are forbidden.
                ++stamp;
                for (std::uint64_t e = off[v]; e < off[v + 1]; ++e) {
                    const std::int32_t nc = c[nbr[e]];
                    if (nc >= 0 && nc < K) forbidden[nc] = stamp;
                }

                // Smallest under-full color v may take that still has room.
                std::int32_t chosen = -1;
                for (std::int32_t cc = 0; cc < K; ++cc) {
                    if (cc == cls || forbidden[cc] == stamp) continue;
                    if (cap[cc] <= 0) continue;            // quick skip; reserve confirms
                    if (reserve_slot(&cap[cc])) { chosen = cc; break; }
                }

                if (chosen >= 0) {
                    c[v] = chosen;                         // conflict-free move (see header)
                } else {
                    #pragma omp atomic
                    out_budget += 1;                       // nowhere to put v: refund
                }
            }
        }

        // Fold the reservations back into the running sizes (O(K)).
        std::int64_t moved = 0;
        for (std::int32_t x = 0; x < K; ++x) {
            const std::int64_t entered = cap0[x] - cap[x];
            sizes[x] += entered;
            moved += entered;
        }
        sizes[cls] -= moved;
    }
}
