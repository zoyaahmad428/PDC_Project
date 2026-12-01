// graph.cpp - loaders and CSR construction (task A1). Owner: Zoya.
//
// Memory plan (matters for soc-LiveJournal1, ~69M input pairs, on a 12 GB
// laptop): we keep the raw pairs as two 32-bit arrays (8 bytes per pair),
// build the CSR with a counting pass instead of sorting a big edge list,
// and free the pairs before removing duplicates. Peak is roughly
// 8 bytes/pair (input) + 8 bytes/pair (adj, both directions).
#include "graph.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {

// Opens a file for reading or throws with a clear message.
std::FILE* open_or_throw(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    return f;
}

// Reads one unsigned integer starting at *p, skipping leading spaces/tabs.
// On success moves *p past the number and returns true.
bool read_uint(const char** p, std::uint64_t* out) {
    const char* s = *p;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s < '0' || *s > '9') return false;  // also rejects '-' signs
    char* end = nullptr;
    errno = 0;
    unsigned long long x = std::strtoull(s, &end, 10);
    if (errno == ERANGE) return false;
    *out = x;
    *p = end;
    return true;
}

// True for lines with nothing but whitespace.
bool is_blank(const char* s) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    return *s == '\0';
}

}  // namespace

CSRGraph build_csr(std::uint32_t n, std::vector<std::uint32_t>& src,
                   std::vector<std::uint32_t>& dst) {
    CSRGraph g;
    g.n = n;
    const std::size_t pairs = src.size();

    // 1. Count how many entries each row gets. Every pair (u, v) with
    //    u != v is stored in both rows, which symmetrizes the graph.
    g.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    std::uint64_t self_loops = 0;
    for (std::size_t i = 0; i < pairs; ++i) {
        if (src[i] == dst[i]) { ++self_loops; continue; }
        ++g.offsets[src[i] + 1];
        ++g.offsets[dst[i] + 1];
    }
    // Prefix sum: offsets[v] = start of row v.
    for (std::uint32_t v = 0; v < n; ++v) g.offsets[v + 1] += g.offsets[v];

    // 2. Fill the rows. pos[v] is the next free slot in row v.
    g.adj.resize(g.offsets[n]);
    std::vector<std::uint64_t> pos(g.offsets.begin(), g.offsets.end() - 1);
    for (std::size_t i = 0; i < pairs; ++i) {
        std::uint32_t u = src[i], v = dst[i];
        if (u == v) continue;
        g.adj[pos[u]++] = v;
        g.adj[pos[v]++] = u;
    }
    // The raw pairs are no longer needed: release them before step 3.
    std::vector<std::uint32_t>().swap(src);
    std::vector<std::uint32_t>().swap(dst);
    std::vector<std::uint64_t>().swap(pos);

    // 3. Sort each row and remove duplicates. Rows are independent, so
    //    this is safely parallel. dynamic schedule: rows have very
    //    different lengths on power-law graphs.
    std::vector<std::uint32_t> unique_len(n);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (std::int64_t v = 0; v < static_cast<std::int64_t>(n); ++v) {
        auto first = g.adj.begin() + static_cast<std::ptrdiff_t>(g.offsets[v]);
        auto last  = g.adj.begin() + static_cast<std::ptrdiff_t>(g.offsets[v + 1]);
        std::sort(first, last);
        unique_len[v] = static_cast<std::uint32_t>(std::unique(first, last) - first);
    }

    // 4. Compact the rows to the left so there are no gaps. The write
    //    position w is never ahead of the read position, so copying
    //    row by row from left to right never overwrites unread data.
    const std::uint64_t before = g.adj.size();
    std::uint64_t w = 0;
    for (std::uint32_t v = 0; v < n; ++v) {
        std::uint64_t start = g.offsets[v];
        g.offsets[v] = w;
        std::copy(g.adj.begin() + static_cast<std::ptrdiff_t>(start),
                  g.adj.begin() + static_cast<std::ptrdiff_t>(start + unique_len[v]),
                  g.adj.begin() + static_cast<std::ptrdiff_t>(w));
        w += unique_len[v];
    }
    g.offsets[n] = w;
    g.adj.resize(w);
    g.adj.shrink_to_fit();

    std::fprintf(stderr,
                 "build_csr: %zu input pairs, %llu self-loops dropped, "
                 "%llu duplicate entries dropped\n",
                 pairs, static_cast<unsigned long long>(self_loops),
                 static_cast<unsigned long long>(before - w));
    return g;
}

CSRGraph load_mtx(const std::string& path) {
    std::FILE* f = open_or_throw(path);
    char line[4096];

    // Header: "%%MatrixMarket matrix coordinate <field> <symmetry>".
    if (!std::fgets(line, sizeof line, f) || std::strncmp(line, "%%MatrixMarket", 14) != 0) {
        std::fclose(f);
        throw std::runtime_error(path + ": missing %%MatrixMarket header");
    }
    if (!std::strstr(line, "coordinate")) {
        std::fclose(f);
        throw std::runtime_error(path + ": only 'coordinate' Matrix Market files are supported");
    }

    // Skip '%' comment lines, then read the size line "rows cols nnz".
    std::uint64_t rows = 0, cols = 0, nnz = 0;
    for (;;) {
        if (!std::fgets(line, sizeof line, f)) {
            std::fclose(f);
            throw std::runtime_error(path + ": missing size line");
        }
        if (line[0] == '%' || is_blank(line)) continue;
        const char* p = line;
        if (!read_uint(&p, &rows) || !read_uint(&p, &cols) || !read_uint(&p, &nnz)) {
            std::fclose(f);
            throw std::runtime_error(path + ": bad size line");
        }
        break;
    }
    if (rows != cols) {
        std::fclose(f);
        throw std::runtime_error(path + ": matrix is not square, not a graph");
    }
    if (rows >= std::numeric_limits<std::uint32_t>::max()) {
        std::fclose(f);
        throw std::runtime_error(path + ": too many vertices for 32-bit ids");
    }
    const std::uint32_t n = static_cast<std::uint32_t>(rows);

    // Entries: "i j [value...]", 1-based. Only i and j are used.
    std::vector<std::uint32_t> src, dst;
    src.reserve(nnz);
    dst.reserve(nnz);
    std::uint64_t lineno = 0;
    while (std::fgets(line, sizeof line, f)) {
        ++lineno;
        if (line[0] == '%' || is_blank(line)) continue;
        const char* p = line;
        std::uint64_t i = 0, j = 0;
        if (!read_uint(&p, &i) || !read_uint(&p, &j) || i < 1 || j < 1 || i > n || j > n) {
            std::fclose(f);
            throw std::runtime_error(path + ": bad entry after size line, entry line " +
                                     std::to_string(lineno));
        }
        src.push_back(static_cast<std::uint32_t>(i - 1));
        dst.push_back(static_cast<std::uint32_t>(j - 1));
    }
    std::fclose(f);
    if (src.size() != nnz) {
        throw std::runtime_error(path + ": expected " + std::to_string(nnz) +
                                 " entries, found " + std::to_string(src.size()));
    }
    return build_csr(n, src, dst);
}

CSRGraph load_snap(const std::string& path) {
    std::FILE* f = open_or_throw(path);
    char line[4096];

    // Pass over the file once, keeping the original ids.
    std::vector<std::uint32_t> src, dst;
    std::uint64_t max_id = 0, lineno = 0;
    const std::uint64_t id_limit = std::numeric_limits<std::uint32_t>::max() - 1;
    while (std::fgets(line, sizeof line, f)) {
        ++lineno;
        if (line[0] == '#' || is_blank(line)) continue;
        const char* p = line;
        std::uint64_t u = 0, v = 0;
        if (!read_uint(&p, &u) || !read_uint(&p, &v) || u > id_limit || v > id_limit) {
            std::fclose(f);
            throw std::runtime_error(path + ": bad edge on line " + std::to_string(lineno));
        }
        src.push_back(static_cast<std::uint32_t>(u));
        dst.push_back(static_cast<std::uint32_t>(v));
        max_id = std::max({max_id, u, v});
    }
    std::fclose(f);
    if (src.empty()) throw std::runtime_error(path + ": no edges found");

    // Relabel to 0..n-1. new_id[x] = position of x among the ids that
    // appear, in increasing order, so the vertex order (and therefore
    // Greedy's first-fit order) follows the original ids. The table has
    // one entry per possible id, so refuse absurdly sparse id ranges.
    if (max_id >= (1ull << 30)) {
        throw std::runtime_error(path + ": vertex ids up to " + std::to_string(max_id) +
                                 " would need a too-large relabel table");
    }
    const std::uint32_t NOT_SEEN = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> new_id(max_id + 1, NOT_SEEN);
    for (std::size_t i = 0; i < src.size(); ++i) {
        new_id[src[i]] = 0;  // mark as present
        new_id[dst[i]] = 0;
    }
    std::uint32_t n = 0;
    for (std::uint64_t x = 0; x <= max_id; ++x)
        if (new_id[x] != NOT_SEEN) new_id[x] = n++;
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = new_id[src[i]];
        dst[i] = new_id[dst[i]];
    }
    std::vector<std::uint32_t>().swap(new_id);

    return build_csr(n, src, dst);
}

CSRGraph load_graph(const std::string& path) {
    const std::string ext = ".mtx";
    if (path.size() >= ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0)
        return load_mtx(path);
    return load_snap(path);
}

void print_graph_info(const CSRGraph& g, std::FILE* out) {
    std::uint32_t max_deg = 0;
    for (std::uint32_t v = 0; v < g.n; ++v) max_deg = std::max(max_deg, g.degree(v));
    const double avg_deg = g.n ? static_cast<double>(g.adj.size()) / g.n : 0.0;
    std::fprintf(out, "n=%u m=%llu max_deg=%u avg_deg=%.3f\n", g.n,
                 static_cast<unsigned long long>(g.num_edges()), max_deg, avg_deg);
}
