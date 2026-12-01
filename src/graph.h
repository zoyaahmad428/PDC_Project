// graph.h - undirected graph in CSR form and loaders (task A1).
//
// Owner: Zoya. Format follows WORKPLAN.md Section 3 ("Global graph"):
//   - undirected, symmetrized, no self-loops, no duplicate edges
//   - vertex ids 0..n-1 (32-bit)
//   - offsets: n+1 entries, 64-bit (2m can exceed 2^31 in larger graphs)
//   - adj:     2m entries, 32-bit; each row is sorted by neighbour id
// Neighbours of v are adj[offsets[v]] .. adj[offsets[v+1] - 1].
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct CSRGraph {
    std::uint32_t n = 0;                 // number of vertices
    std::vector<std::uint64_t> offsets;  // size n+1
    std::vector<std::uint32_t> adj;      // size 2m (each edge stored both ways)

    // m = number of undirected edges
    std::uint64_t num_edges() const { return adj.size() / 2; }
    std::uint32_t degree(std::uint32_t v) const {
        return static_cast<std::uint32_t>(offsets[v + 1] - offsets[v]);
    }
};

// Matrix Market coordinate file (SuiteSparse). Entries are 1-based; vertex
// i becomes i-1, so n = number of rows (isolated vertices are kept).
// Works for "symmetric" and "general" files; values (if any) are ignored.
CSRGraph load_mtx(const std::string& path);

// SNAP edge list: one "u v" pair per line (spaces or tabs), lines starting
// with '#' are comments. Edges are treated as undirected. Ids that appear in
// the file are relabelled to 0..n-1, keeping their original order.
CSRGraph load_snap(const std::string& path);

// Chooses the loader from the file extension: ".mtx" -> load_mtx,
// anything else (".txt", ".el", ...) -> load_snap.
CSRGraph load_graph(const std::string& path);

// Builds the CSR from a list of directed pairs (src[i], dst[i]) with ids in
// 0..n-1. Adds both directions, drops self-loops and duplicates, and sorts
// each row. Frees src and dst to save memory. Used by both loaders.
CSRGraph build_csr(std::uint32_t n, std::vector<std::uint32_t>& src,
                   std::vector<std::uint32_t>& dst);

// Prints n, m, max degree and average degree on one line.
void print_graph_info(const CSRGraph& g, std::FILE* out = stdout);
