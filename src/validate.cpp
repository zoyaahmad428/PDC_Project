// validate.cpp - full coloring validator (task B1). Owner: Member 2 (Zarpash).
// See validate.h for the contract and what the three checks mean.
#include "validate.h"

#include <cmath>

ValidationResult validate_coloring(const CSRGraph& g,
                                   const std::vector<std::int32_t>& colors) {
    ValidationResult r;

    // Guard: the color array must have exactly one entry per vertex. If not,
    // we cannot check anything meaningfully, so fail early and say so.
    if (colors.size() != g.n) {
        r.valid = false;
        r.message = "color array size (" + std::to_string(colors.size()) +
                    ") does not match number of vertices (" +
                    std::to_string(g.n) + ")";
        return r;
    }

    // --- First pass: colored? largest color id? class sizes? ---
    // We find max_color first so the class_size array can be sized exactly.
    r.max_color = -1;
    for (std::uint32_t v = 0; v < g.n; ++v) {
        const std::int32_t c = colors[v];
        if (c < 0) {
            // Vertex v is uncolored.
            ++r.num_uncolored;
            if (r.first_uncolored < 0) r.first_uncolored = v;
        } else if (c > r.max_color) {
            r.max_color = c;
        }
    }

    // Count how many vertices fall in each color class (only colored ones).
    if (r.max_color >= 0) {
        r.num_colors = r.max_color + 1;
        r.class_size.assign(static_cast<std::size_t>(r.num_colors), 0);
        for (std::uint32_t v = 0; v < g.n; ++v) {
            const std::int32_t c = colors[v];
            if (c >= 0) ++r.class_size[c];
        }
    }

    // --- Balance metrics: mean, population std and RSD of class sizes ---
    // We use the population standard deviation (divide by the number of
    // classes) because the color classes are the whole population, not a
    // sample. RSD = std/mean, reported as a percentage; it is 0 when there is
    // at most one class or no colored vertices.
    if (r.num_colors > 0) {
        double sum = 0.0;
        for (std::uint32_t s : r.class_size) sum += s;
        r.mean_class = sum / r.num_colors;

        double var = 0.0;
        for (std::uint32_t s : r.class_size) {
            const double d = static_cast<double>(s) - r.mean_class;
            var += d * d;
        }
        var /= r.num_colors;
        r.std_class = std::sqrt(var);
        r.rsd_pct = (r.mean_class > 0.0) ? 100.0 * r.std_class / r.mean_class : 0.0;
    }

    // --- Max degree (Delta) for the degree-bound check ---
    for (std::uint32_t v = 0; v < g.n; ++v) {
        const std::uint32_t d = g.degree(v);
        if (d > r.max_degree) r.max_degree = d;
    }
    // Check 3: a proper first-fit coloring never uses more than Delta+1 colors.
    r.within_degree_bound =
        (r.num_colors <= static_cast<std::int32_t>(r.max_degree) + 1);

    // --- Second pass: no edge with two equal colors (Check 2) ---
    // Each undirected edge {v,u} appears twice in CSR (as v->u and u->v); we
    // look at it only from the smaller endpoint (u > v) so every edge is
    // checked and counted once. An edge touching an uncolored vertex is not a
    // same-color conflict; the uncolored vertex is already caught by Check 1.
    for (std::uint32_t v = 0; v < g.n; ++v) {
        const std::int32_t cv = colors[v];
        for (std::uint64_t e = g.offsets[v]; e < g.offsets[v + 1]; ++e) {
            const std::uint32_t u = g.adj[e];
            if (u <= v) continue;                 // see each edge once
            if (cv >= 0 && colors[u] == cv) {     // both colored and equal
                ++r.num_bad_edges;
                if (r.bad_v < 0) { r.bad_v = v; r.bad_u = u; }
            }
        }
    }

    // --- Verdict: valid only if all three checks pass ---
    r.valid = (r.num_uncolored == 0) && (r.num_bad_edges == 0) &&
              r.within_degree_bound;

    // Build a short reason for the first thing that is wrong (if any).
    if (r.num_uncolored > 0) {
        r.message = "vertex " + std::to_string(r.first_uncolored) +
                    " is uncolored (" + std::to_string(r.num_uncolored) +
                    " uncolored in total)";
    } else if (r.num_bad_edges > 0) {
        r.message = "edge (" + std::to_string(r.bad_v) + "," +
                    std::to_string(r.bad_u) + ") joins two vertices of color " +
                    std::to_string(colors[r.bad_v]) + " (" +
                    std::to_string(r.num_bad_edges) + " bad edges in total)";
    } else if (!r.within_degree_bound) {
        r.message = "uses " + std::to_string(r.num_colors) +
                    " colors, more than max_degree + 1 = " +
                    std::to_string(r.max_degree + 1);
    } else {
        r.message = "valid coloring";
    }
    return r;
}

void print_validation(const ValidationResult& r, std::FILE* out) {
    std::fprintf(out, "validation: %s\n", r.valid ? "VALID" : "INVALID");
    std::fprintf(out, "  reason           : %s\n", r.message.c_str());
    std::fprintf(out, "  uncolored        : %u\n", r.num_uncolored);
    std::fprintf(out, "  bad edges        : %llu\n",
                 static_cast<unsigned long long>(r.num_bad_edges));
    std::fprintf(out, "  colors used      : %d\n", r.num_colors);
    std::fprintf(out, "  max degree       : %u  (bound: <= %u colors)\n",
                 r.max_degree, r.max_degree + 1);
    std::fprintf(out, "  within bound     : %s\n",
                 r.within_degree_bound ? "yes" : "no");
    std::fprintf(out, "  mean class size  : %.3f\n", r.mean_class);
    std::fprintf(out, "  std class size   : %.3f\n", r.std_class);
    std::fprintf(out, "  RSD              : %.2f%%\n", r.rsd_pct);
}
