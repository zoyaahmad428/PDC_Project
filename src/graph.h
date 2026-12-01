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

// ---------------------------------------------------------------------------
// Binary CSR file, ".csrbin" (task A2). Layout, all little-endian, no padding:
//
//   offset 0   uint64  magic = CSRBIN_MAGIC ("CSRBIN01")
//   offset 8   uint64  n
//   offset 16  uint64  two_m  (= 2m = number of adj entries)
//   offset 24  uint64  offsets[n+1]
//   then       uint32  adj[two_m]
//
// Because every field has a fixed size, the byte position of offsets[v] and
// adj[e] can be computed directly, so a rank can seek to its own rows and
// never read the rest of the graph.
// ---------------------------------------------------------------------------

constexpr std::uint64_t CSRBIN_MAGIC = 0x31304E4942525343ull;  // bytes "CSRBIN01"

struct CSRBinHeader {
    std::uint64_t magic = 0;
    std::uint64_t n = 0;
    std::uint64_t two_m = 0;
};

// The rows of vertices [lo, hi) of the global graph, as read by one rank.
// offsets are rebased to start at 0 (offsets[0] == 0, size hi-lo+1), so the
// neighbours of global vertex v are adj[offsets[v-lo]] .. adj[offsets[v-lo+1]-1].
// Neighbour ids in adj stay GLOBAL (WORKPLAN Section 3).
struct CSRSlice {
    std::uint32_t n_global = 0;          // n of the whole graph
    std::uint64_t two_m_global = 0;      // 2m of the whole graph
    std::uint32_t lo = 0, hi = 0;        // this slice owns vertices [lo, hi)
    std::vector<std::uint64_t> offsets;  // size hi-lo+1, offsets[0] == 0
    std::vector<std::uint32_t> adj;      // neighbours, global ids
};

// Writes g to path. Writes to "<path>.tmp" first and renames at the end, so
// an interrupted conversion never leaves a half-written .csrbin behind.
void write_csrbin(const CSRGraph& g, const std::string& path);

// Reads and checks only the 24-byte header (to learn n before choosing lo/hi).
CSRBinHeader read_csrbin_header(const std::string& path);

// Reads the whole graph (used at P = 1 and by the converter's check).
CSRGraph read_csrbin(const std::string& path);

// Reads only the rows of vertices [lo, hi): (hi-lo+1) offsets and the
// matching adj range. Requires lo <= hi <= n.
CSRSlice read_csrbin_slice(const std::string& path, std::uint32_t lo, std::uint32_t hi);
