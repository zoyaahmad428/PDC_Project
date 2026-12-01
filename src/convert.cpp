// convert.cpp - turn a raw graph (.mtx or SNAP .txt) into a .csrbin file
// (task A2). Owner: Zoya. Separate small program, not part of the timed run.
//
// Build (one line):
//   mpicxx -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra src/convert.cpp src/graph.cpp -o convert
// Usage:  ./convert <input.mtx|input.txt> <output.csrbin>   convert + verify
//         ./convert --info <file.csrbin>                    print n, m, degrees
//
// After writing, the converter reads the .csrbin back and compares it with
// the graph in memory, so a successful run means the file loads correctly.
// Only then is it safe to delete the raw download.
#include "graph.h"

#include <cstdio>
#include <cstring>
#include <exception>

static int usage() {
    std::fprintf(stderr,
                 "usage: convert <input.mtx|input.txt> <output.csrbin>\n"
                 "       convert --info <file.csrbin>\n");
    return 2;
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::strcmp(argv[1], "--info") == 0) {
            print_graph_info(read_csrbin(argv[2]));
            return 0;
        }
        if (argc != 3) return usage();

        std::fprintf(stderr, "loading %s\n", argv[1]);
        CSRGraph g = load_graph(argv[1]);
        print_graph_info(g);

        std::fprintf(stderr, "writing %s\n", argv[2]);
        write_csrbin(g, argv[2]);

        // Read back and compare everything (offsets and adj).
        CSRGraph check = read_csrbin(argv[2]);
        if (check.n != g.n || check.offsets != g.offsets || check.adj != g.adj) {
            std::fprintf(stderr, "ERROR: %s does not match the loaded graph\n", argv[2]);
            return 1;
        }
        std::fprintf(stderr, "verified: %s reads back identical\n", argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
