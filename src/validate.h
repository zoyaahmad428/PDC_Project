// validate.h - full coloring validator (task B1). Owner: Member 2 (Zarpash).
//
// This is the SEQUENTIAL, whole-graph validator. It takes a global CSR graph
// and a global color array (one color per vertex, same ids the engines use:
// 0,1,2,... and -1 for "uncolored") and checks that the coloring is a proper
// graph coloring. It is used two ways:
//   * as the ground-truth check in the small-graph tests (data/small/);
//   * by the distributed validator (task B9): after the final MPI round, for
//     small graphs rank 0 gathers all colors and calls validate_coloring to
//     confirm the fast distributed check and the full check agree.
//
// It checks the three properties from WORKPLAN Section 1 (task B1):
//   1. every vertex is colored        (colors[v] >= 0 for all v)
//   2. no edge joins two equal colors (a proper coloring)
//   3. colors used <= max_degree + 1  (the first-fit Greedy guarantee: a
//      vertex of degree d sees at most d colors, so Delta+1 colors always
//      suffice; using more means something is wrong)
// and it also reports the balance metrics the report needs: the size of each
// color class and their RSD (relative standard deviation = std/mean, in %),
// which is the balance measure used by the paper.
//
// The validator depends only on the CSRGraph type in graph.h (all of whose
// accessors are inline), so it does not link against graph.cpp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "graph.h"

struct ValidationResult {
    bool valid = false;  // true only if all three checks pass

    // ---- Check 1: every vertex colored ----
    std::uint32_t num_uncolored = 0;     // how many vertices have color < 0
    std::int64_t  first_uncolored = -1;  // id of the first one, or -1 if none

    // ---- Check 2: no edge with equal colors ----
    // Each undirected edge is counted once (we only look at neighbours u > v).
    std::uint64_t num_bad_edges = 0;
    std::int64_t  bad_u = -1, bad_v = -1;  // first conflicting edge, or -1,-1

    // ---- Check 3: colors used <= max_degree + 1 ----
    std::uint32_t max_degree = 0;    // Delta of the graph
    std::int32_t  max_color  = -1;   // largest color id used, -1 if none used
    std::int32_t  num_colors = 0;    // max_color + 1 (0 if none used)
    bool within_degree_bound = false;  // num_colors <= max_degree + 1

    // ---- Balance metrics (always computed, even if invalid) ----
    std::vector<std::uint32_t> class_size;  // class_size[c] = #vertices of color c
    double mean_class = 0.0;  // mean color-class size
    double std_class  = 0.0;  // population standard deviation of class sizes
    double rsd_pct    = 0.0;  // 100 * std/mean ; 0 if no colors used

    std::string message;  // short human-readable reason for the first failure
};

// Validate `colors` (size must equal g.n) as a coloring of g.
ValidationResult validate_coloring(const CSRGraph& g,
                                   const std::vector<std::int32_t>& colors);

// Print a one-block human-readable report of r to `out`.
void print_validation(const ValidationResult& r, std::FILE* out = stdout);
