// stats.h - shared counters for one run of the coloring program (task A3).
//
// Owner: Zoya. Fields follow WORKPLAN.md Section 3 ("Stats object").
// Filled by: the MPI driver (times, rounds, colors, cut conflicts) and the
// local engines (retries, waits, critical-set size).
//
// Threading rule: this struct is NOT thread-safe. Inside an OpenMP parallel
// region each thread counts into its own local variables, and adds them to
// the Stats object once at the end (e.g. with an OpenMP reduction or a
// critical section). This keeps the hot loop free of shared writes, so the
// counters do not slow down the thing they measure.
#pragma once

#include <cstdint>
#include <vector>

struct Stats {
    // ---- Times in milliseconds (driver) ----
    double total_ms   = 0.0;  // whole coloring kernel, max over ranks
    double compute_ms = 0.0;  // time inside the local engine
    double comm_ms    = 0.0;  // boundary exchange + Allreduce

    // ---- Distributed rounds (driver) ----
    int rounds = 0;           // rounds until 0 cross-rank conflicts
    int colors = 0;           // number of colors = global max color + 1

    // ---- Local engine synchronization counters (engines) ----
    // retries: times a vertex withdrew its color and was colored again
    // waits:   times a thread had to wait for another one. ColorAtomic: one
    //          per (v, u) pair where neighbour u > v holds TENTATIVE(k),
    //          however long the spin lasts (the spin count depends on the OS
    //          scheduler, not the algorithm). ColorLock may count lock waits.
    // critical_total: sum over all coloring attempts of the critical-set size
    std::int64_t retries        = 0;
    std::int64_t waits          = 0;
    std::int64_t critical_total = 0;

    // ---- Cross-rank conflicts (driver) ----
    // cut_conflicts[r] = global number of conflicting cut edges found in
    // round r (after MPI_Allreduce). The CSV column is the sum of all rounds.
    std::vector<std::int64_t> cut_conflicts;

    std::int64_t total_cut_conflicts() const {
        std::int64_t sum = 0;
        for (std::int64_t c : cut_conflicts) sum += c;
        return sum;
    }

    // Reset everything, e.g. between repetitions of the same configuration.
    void reset() { *this = Stats(); }
};
