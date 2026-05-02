#ifndef ALPHA_NEARNESS_H
#define ALPHA_NEARNESS_H

// =============================================================================
// alpha_nearness.h
//
// Computes the LKH alpha-nearness measure for every edge (i,j) in a TSP
// instance.
//
// Definition
// ----------
//   alpha(i,j) = cost(i,j)  −  bottleneck(i,j)
//
// where bottleneck(i,j) is the maximum edge weight on the unique path from
// node i to node j in the minimum spanning tree (MST) of the graph.
//
// Interpretation
// --------------
//   • An MST edge has alpha = 0  (it is its own bottleneck on the path).
//   • Non-MST edges have alpha ≥ 0; a smaller value means the edge is
//     "nearly" an MST edge and thus more likely to appear in the optimal tour.
//   • After normalisation to [0,1], alpha is used as feature f[11] in the
//     autologistic edge classifier.
//
// Algorithm
// ---------
//   1. Build MST via Prim's algorithm                      O(n²)
//   2. For every source node s, DFS the MST tree to fill
//      bottleneck[s][t] = max edge weight on s→t path      O(n²)
//   3. alpha[i][j] = max(0, cost(i,j) − bottleneck[i][j])
//   4. Normalise: divide all values by max_alpha → [0,1]
//
// Usage
// -----
//   #include "alpha_nearness.h"
//   // costs[i][j] = symmetric n×n distance matrix
//   auto alpha = TSP::compute_alpha_nearness(n, costs);
//   double a_ij = alpha[i][j];   // in [0,1]
// =============================================================================

#include <cstdint>
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace TSP {

// Returns an n×n symmetric matrix of normalised alpha-nearness values ∈ [0,1].
// costs must be an n×n symmetric matrix with costs[i][i] = 0.
inline std::vector<std::vector<double>>
compute_alpha_nearness(std::uint32_t n,
                       const std::vector<std::vector<double>>& costs)
{
    std::vector<std::vector<double>> alpha(n, std::vector<double>(n, 0.0));
    if (n < 2) return alpha;

    // ------------------------------------------------------------------
    // Step 1: Prim's MST
    //   key[v]    = cheapest edge weight connecting v to the current MST
    //   parent[v] = which MST node v is connected to
    // ------------------------------------------------------------------
    std::vector<double>        key(n, std::numeric_limits<double>::max());
    std::vector<std::uint32_t> parent(n, 0);
    std::vector<bool>          in_mst(n, false);
    key[0] = 0.0;

    for (auto step = 0u; step < n; ++step) {
        // Pick the cheapest non-MST node
        std::uint32_t u   = 0;
        double        min_key = std::numeric_limits<double>::max();
        for (auto v = 0u; v < n; ++v)
            if (!in_mst[v] && key[v] < min_key) { min_key = key[v]; u = v; }
        in_mst[u] = true;

        // Relax edges from u
        for (auto v = 0u; v < n; ++v)
            if (!in_mst[v] && v != u && costs[u][v] < key[v]) {
                key[v]    = costs[u][v];
                parent[v] = u;
            }
    }

    // Build undirected MST adjacency list
    // mst_adj[u] = { (v, edge_weight), ... }
    std::vector<std::vector<std::pair<std::uint32_t, double>>> mst_adj(n);
    for (auto v = 1u; v < n; ++v) {
        auto   u = parent[v];
        double w = costs[u][v];
        mst_adj[u].emplace_back(v, w);
        mst_adj[v].emplace_back(u, w);
    }

    // ------------------------------------------------------------------
    // Step 2: For every source s, DFS the MST to compute bottleneck[s][t]
    //   = maximum edge weight on the unique s→t path in the MST.
    // ------------------------------------------------------------------
    std::vector<std::vector<double>> bottleneck(n, std::vector<double>(n, 0.0));
    std::vector<std::uint32_t> stack;
    stack.reserve(n);

    for (auto s = 0u; s < n; ++s) {
        std::vector<double> bn(n, -1.0);
        bn[s] = 0.0;
        stack.clear();
        stack.push_back(s);

        while (!stack.empty()) {
            auto cur = stack.back(); stack.pop_back();
            for (auto& [nb, w] : mst_adj[cur]) {
                if (bn[nb] < 0.0) {                    // not yet visited
                    bn[nb] = std::max(bn[cur], w);
                    stack.push_back(nb);
                }
            }
        }
        bottleneck[s] = std::move(bn);
    }

    // ------------------------------------------------------------------
    // Step 3: alpha[i][j] = cost(i,j) − bottleneck[i][j]  (≥ 0)
    // Step 4: normalise by max_alpha so all values ∈ [0,1]
    // ------------------------------------------------------------------
    double max_alpha = 0.0;
    for (auto i = 0u; i < n; ++i)
        for (auto j = i + 1; j < n; ++j) {
            double a = costs[i][j] - bottleneck[i][j];
            if (a < 0.0) a = 0.0;          // numerical guard for MST edges
            alpha[i][j] = a;
            alpha[j][i] = a;
            if (a > max_alpha) max_alpha = a;
        }

    if (max_alpha > 1e-9)
        for (auto i = 0u; i < n; ++i)
            for (auto j = 0u; j < n; ++j)
                alpha[i][j] /= max_alpha;

    return alpha;
}

} // namespace TSP

#endif // ALPHA_NEARNESS_H
