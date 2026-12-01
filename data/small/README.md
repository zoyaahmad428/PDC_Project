# Hand-checkable small graphs (task B2)

Seven tiny graphs in Matrix Market `coordinate ... symmetric` format, used
**only for correctness** (never for timing). Each edge is listed once; the
loader (`load_mtx`) symmetrizes, so `1 2` means the undirected edge {0,1}.
File ids are **1-based** (Matrix Market convention); vertex *k* in the tables
below is written as *k+1* in the `.mtx` file.

## Expected first-fit Greedy colors

These are the colors produced by the reference **first-fit Greedy** (task A5,
`src/greedy.cpp`) at P = 1, T = 1, visiting vertices in **vertex-id order
0, 1, 2, ...**. First-fit means: for each vertex in turn, give it the smallest
color (0, 1, 2, ...) not already used by one of its neighbours. All colorings
below were worked out by hand and then confirmed against the actual Greedy
output.

Use these as the ground truth in tests: **ColorLock with T = 1 must reproduce
these exactly** (task B6), and every engine must produce a *valid* coloring of
each graph (not necessarily the same colors).

| File | Graph | n | m | Max deg | Expected Greedy colors (vertex 0..n-1) | #colors |
|---|---|---|---|---|---|---|
| `p6.mtx` | Path P6 | 6 | 5 | 2 | `[0, 1, 0, 1, 0, 1]` | 2 |
| `c5.mtx` | Cycle C5 (odd) | 5 | 5 | 2 | `[0, 1, 0, 1, 2]` | 3 |
| `star_k1_5.mtx` | Star K1,5 | 6 | 5 | 5 | `[0, 1, 1, 1, 1, 1]` | 2 |
| `k3_3.mtx` | Complete bipartite K3,3 | 6 | 9 | 3 | `[0, 0, 0, 1, 1, 1]` | 2 |
| `k5.mtx` | Complete graph K5 | 5 | 10 | 4 | `[0, 1, 2, 3, 4]` | 5 |
| `petersen.mtx` | Petersen | 10 | 15 | 3 | `[0, 1, 0, 1, 2, 1, 0, 2, 2, 1]` | 3 |
| `cube8.mtx` | 3-cube Q3 (8 vertices) | 8 | 12 | 3 | `[0, 1, 1, 0, 1, 0, 0, 1]` | 2 |

`m` is the number of undirected edges after symmetrizing and removing
self-loops/duplicates, as our own loader reports it.

## How each coloring is reached (hand trace)

For every vertex, only its **already-colored, lower-id** neighbours constrain
it (higher-id neighbours are still uncolored when it is visited).

- **P6** (path 0-1-2-3-4-5): colors just alternate 0,1,0,1,0,1. Chromatic
  number 2, and Greedy hits it.
- **C5** (cycle 0-1-2-3-4-0): 0,1,0,1 around the path, then vertex 4 sees
  both neighbour 0 (color 0) and neighbour 3 (color 1), so it takes 2. An odd
  cycle needs 3 colors.
- **K1,5** (centre 0, leaves 1..5): centre gets 0; every leaf sees only the
  centre (0), so each takes 1. 2 colors, independent of the number of leaves.
- **K3,3** (parts {0,1,2} and {3,4,5}): vertices 0,1,2 have no edges among
  themselves, so each takes 0; then 3,4,5 each see all of {0,1,2} at color 0
  and take 1. Bipartite, 2 colors.
- **K5** (every pair adjacent): each new vertex sees all previous colors, so
  the colors are forced to 0,1,2,3,4. Needs 5 colors; max degree is 4, so this
  is exactly the `max_degree + 1` bound.
- **Petersen** (outer cycle 0-1-2-3-4, inner pentagram 5..9, spokes i--i+5):
  tracing in id order gives `[0,1,0,1,2,1,0,2,2,1]`, using 3 colors (Petersen's
  chromatic number).
- **Q3 / cube8** (ids are 3-bit numbers; edge = differ in one bit): the colors
  come out as the parity of each id's bit count, `[0,1,1,0,1,0,0,1]`.
  Bipartite, 2 colors.

## Why these graphs

- **P6, C5**: smallest path and odd cycle — check 2-coloring and the odd-cycle
  "+1" color.
- **K1,5 (star)**: one high-degree hub with many degree-1 leaves — a tiny
  stand-in for the hubs in `soc-LiveJournal1`.
- **K3,3, Q3**: bipartite graphs where the answer (2 colors) is obvious by
  hand, but the structure is non-trivial.
- **K5**: a clique — forces the maximum number of colors and exercises the
  `colors <= max_degree + 1` bound in the validator.
- **Petersen**: a well-known 3-regular, 3-chromatic graph; a good general
  correctness case that is still small enough to check by hand.
