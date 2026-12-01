// partition.h - 1D block partition and each rank's local part (task A4).
//
// Owner: Zoya. Follows WORKPLAN.md Section 3 ("Local part on each rank").
//
// Rank r of P owns the contiguous block of global vertex ids
//   [block_lo(n, P, r), block_lo(n, P, r+1))
// Block sizes differ by at most 1. Neighbour ids in adj stay GLOBAL.
//
// Color array layout on each rank (size n_local + ghosts.size()):
//   slots [0, n_local)                  colors of local vertices lo..hi-1
//                                       (vertex v is in slot v - lo)
//   slots [n_local, n_local + #ghosts)  read-only copies of ghost colors,
//                                       in the same order as `ghosts`
// nbr_slot[e] gives the slot of neighbour adj[e] directly, so an engine never
// has to search for a ghost while coloring.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph.h"

// First global id owned by rank r: floor(n * r / P). block_lo(n, P, P) == n.
std::uint32_t block_lo(std::uint32_t n, int P, int r);

// Rank that owns global vertex v (inverse of block_lo).
int block_owner(std::uint32_t n, int P, std::uint32_t v);

struct LocalPart {
    int rank = 0, nprocs = 1;
    std::uint32_t n_global = 0;
    std::uint32_t lo = 0, hi = 0;           // this rank owns global ids [lo, hi)
    std::uint32_t n_local = 0;              // hi - lo

    // CSR rows of the local vertices. Row of global vertex v (lo <= v < hi)
    // is adj[offsets[v-lo]] .. adj[offsets[v-lo+1]-1]. Ids are GLOBAL.
    std::vector<std::uint64_t> offsets;     // size n_local + 1, offsets[0] == 0
    std::vector<std::uint32_t> adj;
    // Color-array slot of each adj entry (same length as adj), see above.
    std::vector<std::uint32_t> nbr_slot;

    // is_boundary[v-lo] = 1 if v has at least one neighbour on another rank,
    // 0 if v is interior (all neighbours local).
    std::vector<std::uint8_t> is_boundary;
    std::vector<std::uint32_t> boundary;    // global ids of boundary vertices, ascending

    // Ghosts: remote vertices adjacent to at least one local vertex, sorted
    // ascending by global id. Because blocks are contiguous and in rank
    // order, sorting by id also groups the ghosts by owner rank.
    std::vector<std::uint32_t> ghosts;

    // send_to[q]   = my boundary vertices that have a neighbour on rank q
    //                (global ids, ascending). Their colors are sent to q.
    // recv_from[q] = my ghosts that rank q owns (global ids, ascending).
    // For every pair of ranks, rank q's send_to[r] equals rank r's
    // recv_from[q], element by element. So when q sends the colors of
    // send_to[r] in that order, r knows which ghost each color belongs to
    // without sending any ids. Both are empty for q == rank.
    std::vector<std::vector<std::uint32_t>> send_to;
    std::vector<std::vector<std::uint32_t>> recv_from;

    // Slot of a GLOBAL id in the color array: local vertex or ghost.
    // Binary search for ghosts, so use nbr_slot in hot loops instead.
    // Returns UINT32_MAX if u is neither local nor a ghost.
    std::uint32_t slot_of(std::uint32_t u) const;

    std::uint32_t degree(std::uint32_t v) const {       // v is a GLOBAL id
        return static_cast<std::uint32_t>(offsets[v - lo + 1] - offsets[v - lo]);
    }
};

// Builds the local part of rank `rank` from its slice (which must be the
// block [block_lo(n,P,rank), block_lo(n,P,rank+1))). Takes the slice's
// arrays over (moves them) to avoid a copy.
LocalPart build_local_part(CSRSlice&& slice, int rank, int P);

// Convenience: read the .csrbin header, compute this rank's block, read only
// that slice and build the local part.
LocalPart load_local_part(const std::string& csrbin_path, int rank, int P);
