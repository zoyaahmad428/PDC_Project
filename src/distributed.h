// distributed.h - the MPI distributed coloring driver (task B4). Owner: Member 2.
//
// Each MPI rank owns a 1D block of the vertices and colors it with a shared-
// memory local engine (ColorAtomic / ColorLock / IterSolve / Greedy). Ranks
// cannot read each other's memory, so conflicts on edges BETWEEN ranks ("cut
// edges") are fixed in rounds, following Boman et al. 2005:
//
//   round:
//     1. the local engine colors this rank's still-uncolored local vertices,
//        treating already-known ghost (remote-neighbour) colors as forbidden;
//     2. exchange boundary colors with MPI_Alltoallv, so every rank refreshes
//        its ghost copies;
//     3. on every cut edge whose two endpoints have the same color, the
//        endpoint with the LARGER global id uncolors itself. Both ranks apply
//        this identical rule to their own endpoint, so no extra message is
//        needed to agree who recolors;
//     4. MPI_Allreduce the number of such conflicts; stop when it is 0.
//
// Only the master thread calls MPI (MPI_THREAD_FUNNELED): every MPI call here
// is in serial driver code, never inside the engine's OpenMP region.
#pragma once

// We use only MPI's C API. Skip the deprecated C++ bindings header that mpi.h
// would otherwise pull in - it triggers -Wcast-function-type under -Wextra and
// has nothing we need. (Both macros so it works with OpenMPI and MPICH.)
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "partition.h"
#include "stats.h"

// A local (shared-memory) coloring engine, i.e. the "Local engine contract"
// from WORKPLAN Section 3. color_greedy / color_itersolve / color_colorlock /
// color_coloratomic all match this type.
using LocalEngine = std::function<void(const LocalPart&, std::vector<std::int32_t>&,
                                       const std::vector<std::uint32_t>&, int, Stats&)>;

// Color the graph stored in csrbin_path across every rank of `comm`.
// On return:
//   part   - this rank's local part (ids, CSR rows, ghosts, send/recv lists)
//   colors - this rank's color array: local slots [0, n_local) hold the final
//            colors of this rank's vertices; the ghost slots that follow hold
//            the last exchanged neighbour colors.
//   stats  - total/compute/comm time in ms (max over ranks), rounds, cut
//            conflicts per round, global number of colors, and the engine's
//            retries/waits/critical_total (summed over ranks).
// MPI must already be initialized with MPI_THREAD_FUNNELED.
void run_distributed(MPI_Comm comm, const std::string& csrbin_path,
                     const LocalEngine& engine, int threads,
                     LocalPart& part, std::vector<std::int32_t>& colors, Stats& stats);
