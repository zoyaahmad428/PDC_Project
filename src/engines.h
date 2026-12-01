// engines.h - declarations of every coloring and balancing engine.
//
// Created by Member 2 (task B5). Each engine is defined in its own .cpp file;
// this header is the single place the driver (task B4) and the CLI (task B7)
// include to call them by name.
//
// All COLORING engines share one signature, the "Local engine contract" from
// WORKPLAN Section 3:
//   part      this rank's local part (at P = 1, the whole graph)
//   colors    color array: local slots [0, n_local) then read-only ghost
//             slots; color ids start at 0, and -1 means uncolored. The engine
//             writes only local slots and only ever reads ghost slots.
//   to_color  GLOBAL ids of the local vertices to color this round
//   threads   number of OpenMP threads to use
//   stats     synchronization counters (retries, waits, critical_total)
// The engine colors exactly the vertices in to_color so that no two local
// vertices conflict and none conflicts with an already-colored ghost. Any
// engine-internal state is gone when it returns: every slot holds a plain
// color id or -1.
//
// BALANCING engines take no to_color (they rebalance an existing full
// coloring) and run shared-memory only (P = 1).
#pragma once

#include <cstdint>
#include <vector>

#include "partition.h"
#include "stats.h"

// ---- Coloring engines owned by Member 2 (Zarpash) ----
void color_itersolve(const LocalPart& part, std::vector<std::int32_t>& colors,
                     const std::vector<std::uint32_t>& to_color, int threads, Stats& stats);
void color_colorlock(const LocalPart& part, std::vector<std::int32_t>& colors,
                     const std::vector<std::uint32_t>& to_color, int threads, Stats& stats);

// ---- Coloring engines owned by Zoya (declarations placed here at her
//      request; the definitions live in her .cpp files) ----
void color_greedy(const LocalPart& part, std::vector<std::int32_t>& colors,
                  const std::vector<std::uint32_t>& to_color, int threads, Stats& stats);
void color_coloratomic(const LocalPart& part, std::vector<std::int32_t>& colors,
                       const std::vector<std::uint32_t>& to_color, int threads, Stats& stats);

// ---- Balancing engines (shared-memory only, P = 1) ----
void balance_clu(const LocalPart& part, std::vector<std::int32_t>& colors,  // Member 2, task B8
                 int threads, Stats& stats);
void balance_coloratomic(const LocalPart& part, std::vector<std::int32_t>& colors,  // Zoya, task A8
                         int threads, Stats& stats);
