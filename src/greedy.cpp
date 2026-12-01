// greedy.cpp - sequential first-fit Greedy coloring (task A5). Owner: Zoya.
//
// The reference algorithm (Welsh and Powell): visit vertices in order; for
// each one, mark the colors of its neighbours as forbidden and take the
// smallest color that is not forbidden. All speedups are measured against
// this function at P = 1, T = 1, and ColorAtomic with T = 1 must produce
// exactly the same colors.
//
// It follows the local engine contract (WORKPLAN Section 3), so the driver
// can call it like any other engine:
//   part      this rank's local part (P = 1: the whole graph)
//   colors    color array, local slots then ghost slots (see partition.h);
//             -1 = uncolored. Ghost slots are only read.
//   to_color  GLOBAL ids of the local vertices to color, in this order
//   threads   ignored: Greedy is sequential by definition
//   stats     not changed: Greedy has no retries, waits or critical sets
#include <algorithm>
#include <cstdint>
#include <vector>

#include "partition.h"
#include "stats.h"

void color_greedy(const LocalPart& part, std::vector<std::int32_t>& colors,
                  const std::vector<std::uint32_t>& to_color, int /*threads*/,
                  Stats& /*stats*/) {
    // The vertices we are about to color must not block each other with old
    // colors from a previous round, so clear them first.
    for (std::uint32_t v : to_color) colors[v - part.lo] = -1;

    // A vertex v with deg(v) neighbours sees at most deg(v) different colors,
    // so one of 0..deg(v) is always free. Colors above deg(v) can therefore
    // be ignored, and the forbidden array only needs max_degree + 1 entries.
    std::uint32_t max_deg = 0;
    for (std::uint32_t v : to_color) max_deg = std::max(max_deg, part.degree(v));

    // Stamp trick: forbidden[c] == stamp means "color c is forbidden for the
    // current vertex". Each vertex gets a new stamp, so the array never has
    // to be cleared between vertices (clearing would cost O(max_deg) each).
    std::vector<std::uint32_t> forbidden(static_cast<std::size_t>(max_deg) + 1, 0);
    std::uint32_t stamp = 0;

    for (std::uint32_t v : to_color) {
        ++stamp;
        const std::uint32_t i = v - part.lo;     // local index = slot of v
        const std::uint32_t deg = part.degree(v);
        for (std::uint64_t e = part.offsets[i]; e < part.offsets[i + 1]; ++e) {
            const std::int32_t c = colors[part.nbr_slot[e]];
            if (c >= 0 && static_cast<std::uint32_t>(c) <= deg) forbidden[c] = stamp;
        }
        std::int32_t k = 0;
        while (forbidden[k] == stamp) ++k;       // first fit
        colors[i] = k;
    }
}
