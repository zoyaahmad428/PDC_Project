// distributed.cpp - MPI distributed coloring driver (task B4). Owner: Member 2.
// See distributed.h for the round structure and the larger-id-recolors rule.
#include "distributed.h"

#include <algorithm>

namespace {

// Times are taken with MPI_Wtime (seconds); we report milliseconds.
inline double now_ms() { return MPI_Wtime() * 1000.0; }

// Pre-computed, round-independent exchange plan for MPI_Alltoallv. The WHICH
// (which local vertex's colour goes to which rank, and which ghost slot each
// received colour fills) never changes across rounds - only the colour VALUES
// do - so we build these index tables once.
struct ExchangePlan {
    std::vector<int> sendcounts, sdispls;   // per rank
    std::vector<int> recvcounts, rdispls;   // per rank
    std::vector<std::uint32_t> send_slots;  // local slot of each value to send, in buffer order
    std::vector<std::uint32_t> recv_slots;  // ghost slot each received value fills, in buffer order
    int total_send = 0, total_recv = 0;
};

ExchangePlan build_plan(const LocalPart& part) {
    const int P = part.nprocs;
    ExchangePlan p;
    p.sendcounts.assign(P, 0);
    p.recvcounts.assign(P, 0);
    p.sdispls.assign(P, 0);
    p.rdispls.assign(P, 0);

    // One value per vertex in send_to[q] (my boundary vertices rank q needs)
    // and one per vertex in recv_from[q] (my ghosts rank q owns). The partition
    // guarantees rank q's send_to[r] matches rank r's recv_from[q] element by
    // element, so no ids travel: position in the buffer identifies the vertex.
    for (int q = 0; q < P; ++q) {
        p.sendcounts[q] = static_cast<int>(part.send_to[q].size());
        p.recvcounts[q] = static_cast<int>(part.recv_from[q].size());
    }
    for (int q = 1; q < P; ++q) {
        p.sdispls[q] = p.sdispls[q - 1] + p.sendcounts[q - 1];
        p.rdispls[q] = p.rdispls[q - 1] + p.recvcounts[q - 1];
    }
    p.total_send = p.sdispls[P - 1] + p.sendcounts[P - 1];
    p.total_recv = p.rdispls[P - 1] + p.recvcounts[P - 1];

    p.send_slots.reserve(p.total_send);
    for (int q = 0; q < P; ++q)
        for (std::uint32_t g : part.send_to[q])
            p.send_slots.push_back(g - part.lo);        // local slot of g

    p.recv_slots.reserve(p.total_recv);
    for (int q = 0; q < P; ++q)
        for (std::uint32_t g : part.recv_from[q])
            p.recv_slots.push_back(part.slot_of(g));    // ghost slot of g
    return p;
}

}  // namespace

void run_distributed(MPI_Comm comm, const std::string& csrbin_path,
                     const LocalEngine& engine, int threads,
                     LocalPart& part, std::vector<std::int32_t>& colors, Stats& stats) {
    int rank = 0, P = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);

    // Each rank reads ONLY its own slice of the .csrbin and builds its local
    // part (Zoya's A2 slice reader + A4 partitioner). This is outside the
    // timed region on purpose: we time only the coloring kernel.
    part = load_local_part(csrbin_path, rank, P);
    const std::uint32_t lo = part.lo;
    const std::uint32_t n_local = part.n_local;

    const ExchangePlan plan = build_plan(part);
    std::vector<std::int32_t> sendbuf(plan.total_send);
    std::vector<std::int32_t> recvbuf(plan.total_recv);

    // Color array: local slots then ghost slots, all uncolored to start.
    colors.assign(static_cast<std::size_t>(n_local) + part.ghosts.size(), -1);

    // Round 0 colors every local vertex; later rounds recolor only the losers.
    std::vector<std::uint32_t> to_color(n_local);
    for (std::uint32_t v = 0; v < n_local; ++v) to_color[v] = lo + v;
    std::vector<std::uint32_t> next_to_color;

    stats.reset();
    double compute_ms = 0.0, comm_ms = 0.0;

    // Barrier so the start time is the same for everyone; time the whole kernel.
    MPI_Barrier(comm);
    const double t_start = now_ms();

    for (;;) {
        // ---- 1. Local engine colors this round's uncolored vertices ----
        const double c0 = now_ms();
        engine(part, colors, to_color, threads, stats);
        compute_ms += now_ms() - c0;

        // ---- 2. Exchange boundary colors (refresh ghost copies) ----
        const double x0 = now_ms();
        for (int i = 0; i < plan.total_send; ++i) sendbuf[i] = colors[plan.send_slots[i]];
        MPI_Alltoallv(sendbuf.data(), plan.sendcounts.data(), plan.sdispls.data(), MPI_INT32_T,
                      recvbuf.data(), plan.recvcounts.data(), plan.rdispls.data(), MPI_INT32_T,
                      comm);
        for (int i = 0; i < plan.total_recv; ++i) colors[plan.recv_slots[i]] = recvbuf[i];
        comm_ms += now_ms() - x0;

        // ---- 3. Resolve cut-edge conflicts: larger global id uncolors ----
        // Only boundary vertices have ghost neighbours, so only they can be in
        // a cut conflict. We count a conflict exactly once, on the rank that
        // owns the loser (the larger-id endpoint), so the Allreduce below is
        // the true global number of cut conflicts.
        std::int64_t local_conflicts = 0;
        next_to_color.clear();
        for (std::uint32_t b : part.boundary) {
            const std::uint32_t slot = b - lo;
            const std::int32_t cb = colors[slot];
            if (cb < 0) continue;  // defensive; a just-colored vertex is >= 0
            bool lose = false;
            for (std::uint64_t e = part.offsets[slot]; e < part.offsets[slot + 1]; ++e) {
                const std::uint32_t s = part.nbr_slot[e];
                if (s < n_local) continue;                 // local neighbour: engine handled it
                if (colors[s] != cb) continue;              // ghost differs: no conflict
                const std::uint32_t w = part.ghosts[s - n_local];  // ghost's global id
                if (b > w) { lose = true; break; }          // I am the larger id: I recolor
            }
            if (lose) {
                colors[slot] = -1;                          // uncolor and recolor next round
                next_to_color.push_back(b);
                ++local_conflicts;
            }
        }

        // ---- 4. Global conflict count; stop when zero ----
        const double r0 = now_ms();
        std::int64_t global_conflicts = 0;
        MPI_Allreduce(&local_conflicts, &global_conflicts, 1, MPI_INT64_T, MPI_SUM, comm);
        comm_ms += now_ms() - r0;

        stats.cut_conflicts.push_back(global_conflicts);
        ++stats.rounds;

        if (global_conflicts == 0) break;
        to_color.swap(next_to_color);  // recolor only the losers next round
    }

    MPI_Barrier(comm);
    double total_ms = now_ms() - t_start;  // reduced in place below, so not const

    // ---- Reduce the metrics across ranks ----
    // Times: the slowest rank is what the user waits for, so report the max.
    MPI_Allreduce(MPI_IN_PLACE, &total_ms,  1, MPI_DOUBLE, MPI_MAX, comm);
    double compute_max = compute_ms, comm_max = comm_ms;
    MPI_Allreduce(MPI_IN_PLACE, &compute_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &comm_max,    1, MPI_DOUBLE, MPI_MAX, comm);
    stats.total_ms = total_ms;
    stats.compute_ms = compute_max;
    stats.comm_ms = comm_max;

    // Number of colors = (global maximum color id) + 1.
    std::int32_t local_max = -1;
    for (std::uint32_t v = 0; v < n_local; ++v) local_max = std::max(local_max, colors[v]);
    std::int32_t global_max = -1;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_INT32_T, MPI_MAX, comm);
    stats.colors = global_max + 1;

    // Engine counters were accumulated per rank; report their global sum.
    std::int64_t local_counts[3] = {stats.retries, stats.waits, stats.critical_total};
    std::int64_t global_counts[3] = {0, 0, 0};
    MPI_Allreduce(local_counts, global_counts, 3, MPI_INT64_T, MPI_SUM, comm);
    stats.retries = global_counts[0];
    stats.waits = global_counts[1];
    stats.critical_total = global_counts[2];
}
