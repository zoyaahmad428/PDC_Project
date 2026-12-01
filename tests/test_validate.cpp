// test_validate.cpp - unit test for the B1 validator. Owner: Member 2.
//
// Builds a few tiny graphs by hand (directly as CSR, so this test does not
// depend on the loaders) and checks that validate_coloring:
//   * accepts proper colorings,
//   * REJECTS a hand-made conflict (two adjacent vertices, same color),
//   * REJECTS an uncolored vertex,
//   * REJECTS a coloring that uses more than max_degree + 1 colors.
//
// Exit status is 0 only if every case behaves as expected, so the stress
// scripts (task B12) can use it as a pass/fail gate.
//
// Build (from the repo root), all on one line:
//   mpicxx -O3 -march=native -fopenmp -Wall -Wextra src/validate.cpp tests/test_validate.cpp -o test_validate
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "../src/validate.h"

// Build an undirected CSRGraph from a list of edges {a,b}. Adds both
// directions and sorts each row, matching graph.h's CSR invariant.
static CSRGraph make_graph(std::uint32_t n,
                           const std::vector<std::pair<std::uint32_t,
                                                       std::uint32_t>>& edges) {
    CSRGraph g;
    g.n = n;
    std::vector<std::vector<std::uint32_t>> rows(n);
    for (const auto& e : edges) {
        rows[e.first].push_back(e.second);
        rows[e.second].push_back(e.first);
    }
    g.offsets.assign(n + 1, 0);
    for (std::uint32_t v = 0; v < n; ++v) {
        std::sort(rows[v].begin(), rows[v].end());
        g.offsets[v + 1] = g.offsets[v] + rows[v].size();
        for (std::uint32_t u : rows[v]) g.adj.push_back(u);
    }
    return g;
}

static int failures = 0;

// Assert that validate_coloring(g, colors).valid equals `want_valid`.
static void expect(const char* name, const CSRGraph& g,
                   const std::vector<std::int32_t>& colors, bool want_valid) {
    ValidationResult r = validate_coloring(g, colors);
    const bool ok = (r.valid == want_valid);
    std::printf("[%s] %s: got %s, expected %s", ok ? "PASS" : "FAIL", name,
                r.valid ? "VALID" : "INVALID",
                want_valid ? "VALID" : "INVALID");
    if (!r.valid) std::printf("  (%s)", r.message.c_str());
    std::printf("\n");
    if (!ok) ++failures;
}

int main() {
    // P6: path 0-1-2-3-4-5. Max degree 2, so a proper 2-coloring exists.
    CSRGraph p6 = make_graph(6, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}});

    // Proper 2-coloring (alternating) -> VALID.
    expect("P6 proper 2-coloring", p6, {0, 1, 0, 1, 0, 1}, true);

    // Conflict: vertices 2 and 3 are adjacent but both color 0 -> INVALID.
    expect("P6 adjacent conflict", p6, {0, 1, 0, 0, 0, 1}, false);

    // Uncolored: vertex 4 left at -1 -> INVALID.
    expect("P6 uncolored vertex", p6, {0, 1, 0, 1, -1, 1}, false);

    // K5: complete graph on 5 vertices. Needs exactly 5 colors; max degree 4,
    // so bound is 4 + 1 = 5. A 0..4 coloring is tight but valid.
    CSRGraph k5 = make_graph(5, {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2},
                                 {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}});
    expect("K5 proper 5-coloring", k5, {0, 1, 2, 3, 4}, true);

    // Too many colors: a proper coloring of P6 that wastes colors (0,1,2,3,4,5)
    // is a valid *proper* coloring but uses 6 colors while max_degree + 1 = 3,
    // so the degree-bound check must reject it -> INVALID.
    expect("P6 exceeds degree bound", p6, {0, 1, 2, 3, 4, 5}, false);

    // Triangle (K3): all three mutually adjacent. Coloring them all 0 is the
    // classic invalid case -> INVALID.
    CSRGraph k3 = make_graph(3, {{0, 1}, {1, 2}, {0, 2}});
    expect("K3 all same color", k3, {0, 0, 0}, false);
    expect("K3 proper 3-coloring", k3, {0, 1, 2}, true);

    std::printf("\n%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
