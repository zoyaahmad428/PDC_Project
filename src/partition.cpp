// partition.cpp - 1D block partition, boundary flags, ghost and send lists
// (task A4). Owner: Zoya. Runs once before the timed kernel.
#include "partition.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

std::uint32_t block_lo(std::uint32_t n, int P, int r) {
    // 64-bit product: n * r can exceed 2^32 for large n.
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(n) * r / P);
}

int block_owner(std::uint32_t n, int P, std::uint32_t v) {
    // Rank r owns v exactly when block_lo(r) <= v, i.e. floor(n*r/P) <= v,
    // which is the same as n*r < P*(v+1), i.e. r <= (P*(v+1) - 1) / n.
    // The owner is the largest such r, so it is that quotient rounded down.
    // (Checked against a linear search for every v and P = 1..16 in testing.)
    return static_cast<int>((static_cast<std::uint64_t>(P) * (v + 1) - 1) / n);
}

std::uint32_t LocalPart::slot_of(std::uint32_t u) const {
    if (u >= lo && u < hi) return u - lo;
    auto it = std::lower_bound(ghosts.begin(), ghosts.end(), u);
    if (it == ghosts.end() || *it != u) return std::numeric_limits<std::uint32_t>::max();
    return n_local + static_cast<std::uint32_t>(it - ghosts.begin());
}

LocalPart build_local_part(CSRSlice&& slice, int rank, int P) {
    if (P < 1 || rank < 0 || rank >= P) throw std::runtime_error("build_local_part: bad rank or P");
    const std::uint32_t n = slice.n_global;
    if (slice.lo != block_lo(n, P, rank) || slice.hi != block_lo(n, P, rank + 1))
        throw std::runtime_error("build_local_part: slice is not this rank's block");

    LocalPart p;
    p.rank = rank;
    p.nprocs = P;
    p.n_global = n;
    p.lo = slice.lo;
    p.hi = slice.hi;
    p.n_local = slice.hi - slice.lo;
    p.offsets = std::move(slice.offsets);
    p.adj = std::move(slice.adj);
    const std::uint32_t lo = p.lo, hi = p.hi;
    auto is_local = [lo, hi](std::uint32_t u) { return u >= lo && u < hi; };

    // 1. Boundary flags, and every remote neighbour id (with repeats).
    p.is_boundary.assign(p.n_local, 0);
    std::vector<std::uint32_t> remote;
    for (std::uint32_t i = 0; i < p.n_local; ++i) {
        for (std::uint64_t e = p.offsets[i]; e < p.offsets[i + 1]; ++e) {
            if (!is_local(p.adj[e])) {
                p.is_boundary[i] = 1;
                remote.push_back(p.adj[e]);
            }
        }
        if (p.is_boundary[i]) p.boundary.push_back(lo + i);
    }

    // 2. Ghosts = remote ids without repeats, ascending.
    std::sort(remote.begin(), remote.end());
    remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
    p.ghosts = std::move(remote);

    // 3. recv_from[q]: the ghosts owned by rank q. ghosts is sorted, so each
    //    list comes out sorted too.
    p.recv_from.assign(P, {});
    for (std::uint32_t g : p.ghosts) p.recv_from[block_owner(n, P, g)].push_back(g);

    // 4. send_to[q]: boundary vertices with at least one neighbour on q.
    //    We visit v in ascending order and add v to send_to[q] at most once
    //    (the back() check), so each list is sorted with no repeats.
    p.send_to.assign(P, {});
    for (std::uint32_t v : p.boundary) {
        for (std::uint64_t e = p.offsets[v - lo]; e < p.offsets[v - lo + 1]; ++e) {
            const std::uint32_t u = p.adj[e];
            if (is_local(u)) continue;
            std::vector<std::uint32_t>& list = p.send_to[block_owner(n, P, u)];
            if (list.empty() || list.back() != v) list.push_back(v);
        }
    }

    // 5. Color-array slot of every adj entry. Entries are independent, so
    //    the loop is parallel; ghosts are found by binary search once here,
    //    instead of on every visit inside the coloring engine.
    p.nbr_slot.resize(p.adj.size());
    const std::int64_t entries = static_cast<std::int64_t>(p.adj.size());
    #pragma omp parallel for schedule(static)
    for (std::int64_t e = 0; e < entries; ++e) p.nbr_slot[e] = p.slot_of(p.adj[e]);

    return p;
}

LocalPart load_local_part(const std::string& csrbin_path, int rank, int P) {
    const CSRBinHeader h = read_csrbin_header(csrbin_path);
    const std::uint32_t n = static_cast<std::uint32_t>(h.n);
    return build_local_part(
        read_csrbin_slice(csrbin_path, block_lo(n, P, rank), block_lo(n, P, rank + 1)), rank, P);
}
