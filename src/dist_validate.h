// dist_validate.h - distributed coloring validation (task B9). Owner: Member 2.
//
// Two checks, used after the MPI driver (B4) finishes:
//
//   distributed_valid()   - the fast check that runs for EVERY grid cell: each
//     rank scans its own vertices' edges (local edges and cut edges to ghosts)
//     for a same-color clash, and MPI_Allreduce sums the error count. Returns
//     the same 1/0 verdict on every rank. This is what fills the CSV `valid`
//     column. It needs no gathering, so it is cheap even on the big graphs.
//
//   gather_full_validate() - a stronger cross-check for SMALL graphs only:
//     gather every rank's colors to rank 0, read the whole graph, and run the
//     full B1 validator (validate.h). Used to confirm that the fast
//     distributed check agrees with the ground-truth validator (see the B9
//     test and the stress tests, B12). Not for the big graphs - rank 0 would
//     have to hold the entire coloring.
#pragma once

#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include <cstdint>
#include <string>
#include <vector>

#include "partition.h"
#include "validate.h"

// Fast distributed check. colors = this rank's color array (local slots then
// ghost slots, as the driver leaves it). Returns 1 if the whole coloring is
// proper and complete, else 0 (identical on every rank).
int distributed_valid(MPI_Comm comm, const LocalPart& part,
                      const std::vector<std::int32_t>& colors);

// Small-graph cross-check. Gathers all local colors to rank 0, reads the whole
// graph from csrbin_path, and runs the full B1 validator. Returns 1/0,
// broadcast so every rank gets the same answer. If result_out is non-null, it
// receives the full ValidationResult on rank 0 (left unchanged on other ranks).
int gather_full_validate(MPI_Comm comm, const LocalPart& part,
                         const std::vector<std::int32_t>& colors,
                         const std::string& csrbin_path,
                         ValidationResult* result_out);
