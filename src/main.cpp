// main.cpp - command-line driver for the distributed coloring program
// (task B7). Owner: Member 2 (Zarpash).
//
// Launched with MPI, for example (all on one line):
//   mpirun -np 8 ./color --graph data/large/road_usa.csrbin --engine coloratomic --threads 4 --reps 6
//
// Each process colors its block with the chosen local engine; the MPI driver
// (task B4) resolves cross-rank conflicts. Rank 0 prints ONE CSV line per
// timed run, in the exact column order of WORKPLAN Section 3:
//
//   dataset,graph,n,m,engine,procs,threads,rep,time_ms,compute_ms,comm_ms,
//   rounds,colors,rsd_pct,retries,waits,cut_conflicts,valid
//
// --reps N means N total runs: the FIRST is a warm-up (discarded) and the
// other N-1 are timed and printed (matching "1 warm-up + 5 timed" with
// --reps 6). --reps 1 does a single timed run with no warm-up.
//
// For the perf study (task A9) --perf-ctl / --perf-ack name the FIFOs of
// `perf stat --control=fifo:ctl,ack`: rank 0 tells perf to enable its counters
// right before each timed kernel and disable them right after, so perf sees
// only the coloring, not the ~0.4 GB graph load. Without these flags the
// program behaves exactly as before.
//
// Only the master thread calls MPI (MPI_THREAD_FUNNELED).
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include <fcntl.h>    // open (perf-control FIFOs)
#include <unistd.h>   // read, write, close

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "distributed.h"
#include "engines.h"
#include "graph.h"
#include "partition.h"
#include "stats.h"

namespace {

const char* const CSV_HEADER =
    "dataset,graph,n,m,engine,procs,threads,rep,time_ms,compute_ms,comm_ms,"
    "rounds,colors,rsd_pct,retries,waits,cut_conflicts,valid";

// Map an engine name to its function. Unknown names return nullptr.
LocalEngine pick_engine(const std::string& name) {
    if (name == "greedy") return color_greedy;
    if (name == "itersolve") return color_itersolve;
    if (name == "colorlock") return color_colorlock;
    if (name == "coloratomic") return color_coloratomic;
    return nullptr;
}

// Distributed validity check: no edge (local or cut) joins two equal colors.
// Each rank scans its local vertices' edges; MPI_Allreduce the error count.
// A cut edge is seen from both ranks, which only over-counts errors, so the
// 0/1 verdict is unaffected. (Task B9 adds the small-graph gather cross-check.)
int distributed_valid(MPI_Comm comm, const LocalPart& part,
                      const std::vector<std::int32_t>& colors) {
    std::int64_t errors = 0;
    for (std::uint32_t slot = 0; slot < part.n_local; ++slot) {
        const std::int32_t cu = colors[slot];
        if (cu < 0) { ++errors; continue; }  // an uncolored vertex is invalid
        for (std::uint64_t e = part.offsets[slot]; e < part.offsets[slot + 1]; ++e) {
            const std::uint32_t s = part.nbr_slot[e];
            if (colors[s] == cu) ++errors;  // local or ghost neighbour, same color
        }
    }
    std::int64_t total = 0;
    MPI_Allreduce(&errors, &total, 1, MPI_INT64_T, MPI_SUM, comm);
    return total == 0 ? 1 : 0;
}

// Relative standard deviation (std/mean, %) of the color-class sizes, computed
// without gathering the whole coloring: each rank histograms its local colors,
// MPI_Allreduce the histogram, then everyone computes the same RSD.
double color_rsd_pct(MPI_Comm comm, const LocalPart& part,
                     const std::vector<std::int32_t>& colors, int ncolors) {
    if (ncolors <= 0) return 0.0;
    std::vector<std::int64_t> local(ncolors, 0), global(ncolors, 0);
    for (std::uint32_t slot = 0; slot < part.n_local; ++slot) {
        const std::int32_t c = colors[slot];
        if (c >= 0 && c < ncolors) ++local[c];
    }
    MPI_Allreduce(local.data(), global.data(), ncolors, MPI_INT64_T, MPI_SUM, comm);
    double sum = 0.0;
    for (std::int64_t s : global) sum += static_cast<double>(s);
    const double mean = sum / ncolors;
    if (mean <= 0.0) return 0.0;
    double var = 0.0;
    for (std::int64_t s : global) {
        const double d = static_cast<double>(s) - mean;
        var += d * d;
    }
    var /= ncolors;
    return 100.0 * std::sqrt(var) / mean;
}

// Controls `perf stat --control=fifo:ctl[,ack]` (task A9). perf starts with its
// counters disabled; we write "enable\n" / "disable\n" to the control FIFO to
// bracket the kernel. If an ack FIFO is given we wait for perf's "ack\n" so the
// enable has taken effect before the kernel runs. Opening the FIFOs O_RDWR
// never blocks on Linux, so a missing perf reader can't hang the program.
// Only rank 0 drives it (the perf study runs at P = 1); no FIFO => a no-op.
struct PerfControl {
    int ctl_fd = -1, ack_fd = -1;
    void open_fifos(const std::string& ctl, const std::string& ack) {
        if (!ctl.empty()) ctl_fd = ::open(ctl.c_str(), O_RDWR);
        if (!ack.empty()) ack_fd = ::open(ack.c_str(), O_RDWR);
    }
    void send(const char* cmd) {
        if (ctl_fd < 0) return;
        if (::write(ctl_fd, cmd, std::strlen(cmd)) < 0) return;  // best-effort
        if (ack_fd >= 0) { char buf[16]; if (::read(ack_fd, buf, sizeof buf) < 0) {} }
    }
    ~PerfControl() {
        if (ctl_fd >= 0) ::close(ctl_fd);
        if (ack_fd >= 0) ::close(ack_fd);
    }
};

// Basename without directory or extension, e.g. ".../road_usa.csrbin" -> "road_usa".
std::string stem(const std::string& path) {
    std::size_t a = path.find_last_of("/\\");
    std::size_t b = path.find_last_of('.');
    a = (a == std::string::npos) ? 0 : a + 1;
    if (b == std::string::npos || b < a) b = path.size();
    return path.substr(a, b - a);
}

void usage(const char* prog) {
    std::fprintf(stderr,
                 "usage: mpirun -np P %s --graph <file.csrbin> --engine <name>\n"
                 "              [--threads T] [--reps N] [--dataset LABEL] [--header]\n"
                 "              [--perf-ctl FIFO] [--perf-ack FIFO] [--balance NAME]\n"
                 "  --engine   : greedy | itersolve | colorlock | coloratomic\n"
                 "  --reps N   : N total runs; first is a discarded warm-up (default 6)\n"
                 "  --balance  : after coloring, rebalance and time it: clu | balcoloratomic (P=1)\n"
                 "  --header   : print the CSV header line and exit\n"
                 "  --perf-ctl : control FIFO of 'perf stat --control=fifo:ctl,ack' (task A9)\n"
                 "  --perf-ack : its ack FIFO (optional; waited on so enable takes effect)\n",
                 prog);
}

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    // --- Parse arguments ---
    std::string graph, engine_name, dataset, perf_ctl, perf_ack, balance;
    int threads = 1, reps = 6;
    bool header = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                if (rank == 0) std::fprintf(stderr, "%s needs a value\n", opt);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--graph")        { const char* v = next("--graph");   if (!v) { MPI_Finalize(); return 2; } graph = v; }
        else if (a == "--engine")  { const char* v = next("--engine");  if (!v) { MPI_Finalize(); return 2; } engine_name = v; }
        else if (a == "--threads") { const char* v = next("--threads"); if (!v) { MPI_Finalize(); return 2; } threads = std::atoi(v); }
        else if (a == "--reps")    { const char* v = next("--reps");    if (!v) { MPI_Finalize(); return 2; } reps = std::atoi(v); }
        else if (a == "--dataset") { const char* v = next("--dataset"); if (!v) { MPI_Finalize(); return 2; } dataset = v; }
        else if (a == "--perf-ctl"){ const char* v = next("--perf-ctl"); if (!v) { MPI_Finalize(); return 2; } perf_ctl = v; }
        else if (a == "--perf-ack"){ const char* v = next("--perf-ack"); if (!v) { MPI_Finalize(); return 2; } perf_ack = v; }
        else if (a == "--balance") { const char* v = next("--balance"); if (!v) { MPI_Finalize(); return 2; } balance = v; }
        else if (a == "--header")  { header = true; }
        else if (a == "-h" || a == "--help") { if (rank == 0) usage(argv[0]); MPI_Finalize(); return 0; }
        else { if (rank == 0) std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); MPI_Finalize(); return 2; }
    }

    if (header) {
        if (rank == 0) std::printf("%s\n", CSV_HEADER);
        MPI_Finalize();
        return 0;
    }

    if (graph.empty() || engine_name.empty()) {
        if (rank == 0) usage(argv[0]);
        MPI_Finalize();
        return 2;
    }
    LocalEngine engine = pick_engine(engine_name);
    if (!engine) {
        if (rank == 0) std::fprintf(stderr, "unknown engine '%s'\n", engine_name.c_str());
        MPI_Finalize();
        return 2;
    }
    if (threads < 1) threads = 1;
    if (reps < 1) reps = 1;
    if (dataset.empty()) dataset = stem(graph);

    // Balancing mode (task B10): after coloring, rebalance the color classes
    // and time THAT. Shared-memory only (P = 1). The CSV engine column shows
    // the balancer so balancing rows are distinct from the coloring rows.
    if (!balance.empty()) {
        if (balance != "clu" && balance != "balcoloratomic") {
            if (rank == 0) std::fprintf(stderr, "unknown balancer '%s' (use clu|balcoloratomic)\n", balance.c_str());
            MPI_Finalize();
            return 2;
        }
        if (P != 1) {
            if (rank == 0) std::fprintf(stderr, "--balance is shared-memory only; run with -np 1\n");
            MPI_Finalize();
            return 2;
        }
    }
    const std::string label = balance.empty() ? engine_name : balance;

    // Global n and m from the file header (cheap: 24 bytes), for the CSV.
    std::uint32_t n = 0;
    std::uint64_t m = 0;
    if (rank == 0) {
        try {
            CSRBinHeader h = read_csrbin_header(graph);
            n = static_cast<std::uint32_t>(h.n);
            m = h.two_m / 2;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
        }
    }

    // --reps N = 1 warm-up (if N>=2) + the rest timed and printed.
    const int warmups = (reps >= 2) ? 1 : 0;

    PerfControl perf;  // perf stat --control around the kernel (task A9)
    if (rank == 0) perf.open_fifos(perf_ctl, perf_ack);

    // Wrap the engine so perf counts ONLY the coloring call, not the graph load
    // that run_distributed does before it (the load touches ~0.4 GB and would
    // otherwise dominate the counters and hide the per-engine cache differences
    // A9 looks for). timed_now gates it so the warm-up is never counted. A9
    // runs at P=1, where there is exactly one engine call per run.
    bool timed_now = false;
    LocalEngine counted = [&](const LocalPart& p, std::vector<std::int32_t>& c,
                              const std::vector<std::uint32_t>& tc, int t, Stats& s) {
        if (timed_now) perf.send("enable\n");
        engine(p, c, tc, t, s);
        if (timed_now) perf.send("disable\n");
    };

    int exit_code = 0;
    for (int run = 0; run < reps; ++run) {
        LocalPart part;
        std::vector<std::int32_t> colors;
        Stats st;
        const bool timed = (run >= warmups);
        timed_now = timed;  // perf (via `counted`) counts only timed coloring calls
        bool ok = true;
        try {
            run_distributed(MPI_COMM_WORLD, graph, counted, threads, part, colors, st);
        } catch (const std::exception& e) {
            if (rank == 0) std::fprintf(stderr, "ERROR: %s\n", e.what());
            ok = false;
        }
        if (!ok) { exit_code = 1; break; }

        // Balancing runs: rebalance the coloring and report the balancer's time
        // (not the coloring time). colors/rsd/valid below reflect the result.
        if (!balance.empty()) {
            Stats bs;
            const double tb = MPI_Wtime();
            if (balance == "clu") balance_clu(part, colors, threads, bs);
            else                  balance_coloratomic(part, colors, threads, bs);
            const double balance_ms = (MPI_Wtime() - tb) * 1000.0;
            st.total_ms = st.compute_ms = balance_ms;
            st.comm_ms = 0.0;
            st.retries = bs.retries;
            st.waits = bs.waits;
            st.critical_total = bs.critical_total;
            std::int32_t mx = -1;  // colors after balancing (P = 1, so local == global)
            for (std::uint32_t v = 0; v < part.n_local; ++v) mx = std::max(mx, colors[v]);
            st.colors = mx + 1;
        }

        const int valid = distributed_valid(MPI_COMM_WORLD, part, colors);
        const double rsd = color_rsd_pct(MPI_COMM_WORLD, part, colors, st.colors);

        if (!timed) continue;  // discard the warm-up

        if (rank == 0) {
            const int rep = run - warmups + 1;  // 1-based timed-run index
            std::printf("%s,%s,%u,%llu,%s,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d,%.3f,%lld,%lld,%lld,%d\n",
                        dataset.c_str(), stem(graph).c_str(), n,
                        static_cast<unsigned long long>(m), label.c_str(),
                        P, threads, rep, st.total_ms, st.compute_ms, st.comm_ms,
                        st.rounds, st.colors, rsd,
                        static_cast<long long>(st.retries),
                        static_cast<long long>(st.waits),
                        static_cast<long long>(st.total_cut_conflicts()), valid);
            std::fflush(stdout);
        }
        if (!valid) exit_code = 1;  // a run that is not valid is a failure
    }

    MPI_Finalize();
    return exit_code;
}
