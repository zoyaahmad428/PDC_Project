// dist_validate.cpp - distributed coloring validation (task B9). Owner: Member 2.
// See dist_validate.h for what the two checks are for.
#include "dist_validate.h"

#include "graph.h"

int distributed_valid(MPI_Comm comm, const LocalPart& part,
                      const std::vector<std::int32_t>& colors) {
    // Every rank looks only at its OWN vertices. For each local vertex u we
    // check all its edges: a local neighbour (slot < n_local) or a ghost
    // (slot >= n_local, a remote copy) must not share u's color. A cut edge is
    // examined from both of its ranks, which only double-counts errors - it
    // never hides one - so the 0/1 verdict is exact. An uncolored local vertex
    // is itself an error (the coloring must be complete).
    std::int64_t errors = 0;
    for (std::uint32_t u = 0; u < part.n_local; ++u) {
        const std::int32_t cu = colors[u];
        if (cu < 0) { ++errors; continue; }
        for (std::uint64_t e = part.offsets[u]; e < part.offsets[u + 1]; ++e) {
            const std::uint32_t s = part.nbr_slot[e];
            if (colors[s] == cu) ++errors;
        }
    }
    std::int64_t total = 0;
    MPI_Allreduce(&errors, &total, 1, MPI_INT64_T, MPI_SUM, comm);
    return total == 0 ? 1 : 0;
}

int gather_full_validate(MPI_Comm comm, const LocalPart& part,
                         const std::vector<std::int32_t>& colors,
                         const std::string& csrbin_path,
                         ValidationResult* result_out) {
    int rank = 0, P = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    const std::uint32_t n = part.n_global;

    // Rank 0 lays out one slot per global vertex. Because the blocks are
    // contiguous and in rank order, gathering local colors in rank order
    // rebuilds the global color array directly (rank r fills [lo_r, hi_r)).
    std::vector<int> recvcounts, displs;
    std::vector<std::int32_t> full;
    if (rank == 0) {
        recvcounts.resize(P);
        displs.resize(P);
        for (int r = 0; r < P; ++r) {
            const std::uint32_t a = block_lo(n, P, r), b = block_lo(n, P, r + 1);
            displs[r] = static_cast<int>(a);
            recvcounts[r] = static_cast<int>(b - a);
        }
        full.resize(n);
    }
    MPI_Gatherv(colors.data(), static_cast<int>(part.n_local), MPI_INT32_T,
                full.data(), recvcounts.data(), displs.data(), MPI_INT32_T, 0, comm);

    // Rank 0 reads the whole graph and runs the ground-truth B1 validator.
    int valid = 0;
    if (rank == 0) {
        CSRGraph g = read_csrbin(csrbin_path);
        ValidationResult vr = validate_coloring(g, full);
        if (result_out) *result_out = vr;
        valid = vr.valid ? 1 : 0;
    }
    MPI_Bcast(&valid, 1, MPI_INT, 0, comm);  // everyone gets the same verdict
    return valid;
}
