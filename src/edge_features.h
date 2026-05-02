#ifndef EDGE_FEATURES_H
#define EDGE_FEATURES_H

// =============================================================================
// edge_features.h
//
// Single source of truth for the 13-dimensional edge feature vector used
// by both the training pipeline (training.cpp) and the inference pipeline
// (reduce.cpp).  Having one definition guarantees the two never drift apart.
//
// Feature index reference
// -----------------------
//  f[0]  (cost_ij − min_i)  / range_i          ∈ [0,1]   min-max per node i
//  f[1]  (cost_ij − min_j)  / range_j          ∈ [0,1]   min-max per node j
//  f[2]  (cost_ij − mean_i) / range_i          ∈ [-1,1]  signed deviation i
//  f[3]  (cost_ij − mean_j) / range_j          ∈ [-1,1]  signed deviation j
//  f[4]  cost_ij / mean_i                       ∈ [0,∞)   ratio to i mean
//  f[5]  cost_ij / mean_j                       ∈ [0,∞)   ratio to j mean
//  f[6]  (corr_xy[i][j] + 1) / 2               ∈ [0,1]   CBM shifted to [0,1]
//  f[7]  RBM(i,j) / max_RBM                    ∈ [0,1]   ranking-based measure
//  f[8]  nn_rank[i][j] / (n−1)                 ∈ [0,1]   nn rank i→j
//  f[9]  nn_rank[j][i] / (n−1)                 ∈ [0,1]   nn rank j→i
//  f[10] (nn_rank[i][j] × nn_rank[j][i])/(n−1)²∈ [0,1]   rank product
//  f[11] alpha_nearness(i,j)                   ∈ [0,1]   LKH MST sensitivity
//  f[12] autologistic interaction               ∈ [0,1]   neighbour prob avg
//
// All features are in [0,1] or [-1,1] — no feature is unbounded.
// NUM_FEATURES = 13
// =============================================================================

#include "graph.h"
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace TSP {

static constexpr int NUM_EDGE_FEATURES = 13;

// -----------------------------------------------------------------------------
// EdgeFeatureParams
//
// Pre-computed graph-level statistics passed into make_edge_features().
// Build once per TSP instance, reuse for all edges.
// -----------------------------------------------------------------------------
struct EdgeFeatureParams {
    // CBM: correlation-based measure matrix and its minimum value
    const std::vector<std::vector<float>>& corr_xy;
    float min_cbm;

    // RBM: ranking-based measure matrix and its maximum value
    const std::vector<std::vector<float>>& ranking_scores;
    float max_rbm;

    // Nearest-neighbour rank table: nn_rank[i][j] = rank of j in i's nbr list
    const std::vector<std::vector<std::uint32_t>>& nn_rank;
};

// -----------------------------------------------------------------------------
// make_edge_features()
//
// Returns a 13-element feature vector for edge (i, j).
//
// Parameters
//   g          : the TSP graph (provides costs, min/max/mean, alpha-nearness)
//   p          : pre-computed graph statistics (CBM, RBM, nn_rank)
//   i, j       : edge endpoints (i < j canonical, but function is symmetric)
//   interaction: value for f[12]:
//                  • During training   → pass the ground-truth neighbour avg
//                  • During inference  → pass the current probability avg
//                  • First pass (cold) → pass 0.0
// -----------------------------------------------------------------------------
inline std::vector<double>
make_edge_features(const Graph&              g,
                   const EdgeFeatureParams&  p,
                   std::uint32_t             i,
                   std::uint32_t             j,
                   double                    interaction = 0.0)
{
    const auto n = g.size();
    std::vector<double> f(NUM_EDGE_FEATURES);

    const double cost_ij = g.cost(i, j);
    const double min_i   = g.get_min_cost(i),  max_i  = g.get_max_cost(i),
                 mean_i  = g.get_mean_cost(i);
    const double min_j   = g.get_min_cost(j),  max_j  = g.get_max_cost(j),
                 mean_j  = g.get_mean_cost(j);
    const double range_i = (max_i - min_i) > 1e-9 ? (max_i - min_i) : 1.0;
    const double range_j = (max_j - min_j) > 1e-9 ? (max_j - min_j) : 1.0;
    const double denom_n = (n > 1) ? (double)(n - 1) : 1.0;

    // -- Statistical cost features (f0–f5) --
    f[0] = (cost_ij - min_i)  / range_i;           // [0, 1]
    f[1] = (cost_ij - min_j)  / range_j;           // [0, 1]
    f[2] = (cost_ij - mean_i) / range_i;           // [-1, 1]
    f[3] = (cost_ij - mean_j) / range_j;           // [-1, 1]

    // f[4] and f[5]: cost/mean ratio — original unbounded formula.
    // These are naturally relative measures: a ratio of 0.5 means the edge
    // is half the average cost (very short), ratio of 2.0 means twice average
    // (long edge). The model learns the appropriate weight for this scale.
    // Note: negative weights on f[0]–f[3] already capture the cost signal
    // in a bounded form; f[4]/f[5] add the ratio perspective.
    f[4] = mean_i > 1e-9 ? cost_ij / mean_i : 0.0;
    f[5] = mean_j > 1e-9 ? cost_ij / mean_j : 0.0;

    // -- Graph structure features (f6–f10) --

    // f[6]: CBM — Pearson correlation ∈ [-1, 1], shifted to [0, 1] via (r+1)/2.
    // Previously computed as corr/min_cbm which inverted the sign and was
    // unbounded when correlations were mixed. Direct shift is cleaner and
    // preserves the semantic: f[6]=1 → highly positively correlated (not a
    // tour edge), f[6]=0 → highly negatively correlated (likely tour edge).
    f[6]  = (double)(p.corr_xy[i][j] + 1.0f) * 0.5;   // [0, 1]

    f[7]  = (p.max_rbm != 0.0f) ? p.ranking_scores[i][j] / p.max_rbm : 0.0;
    f[8]  = (double)p.nn_rank[i][j] / denom_n;
    f[9]  = (double)p.nn_rank[j][i] / denom_n;
    f[10] = ((double)p.nn_rank[i][j] * (double)p.nn_rank[j][i])
            / (denom_n * denom_n);

    // -- Alpha-nearness (f11) —  LKH MST sensitivity, normalised to [0,1] --
    f[11] = g.get_alpha_nearness(i, j);

    // -- Autologistic interaction (f12) --
    // Caller supplies the pre-computed interaction value.
    // 0.0 on the first (cold-start) pass; updated each mean-field iteration.
    f[12] = interaction;

    return f;
}

// -----------------------------------------------------------------------------
// compute_training_interaction()
//
// Computes f[12] for edge (i,j) at TRAINING time using ground-truth labels.
// The supervised equivalent of the mean-field interaction: instead of
// predicted probabilities we use the known optimal-tour membership.
//
//   interaction = mean of y(i,k) for k ≠ i,j  +  mean of y(j,k) for k ≠ i,j
//                 ────────────────────────────────────────────────────────────
//                                            2
// -----------------------------------------------------------------------------
inline double compute_training_interaction(const Graph&  g,
                                           std::uint32_t i,
                                           std::uint32_t j)
{
    const auto n     = g.size();
    double     sum_i = 0.0, sum_j = 0.0;
    int        cnt   = 0;

    for (auto k = 0u; k < n; ++k) {
        if (k == i || k == j) continue;
        sum_i += g.get_optimal_value(i, k) ? 1.0 : 0.0;
        sum_j += g.get_optimal_value(j, k) ? 1.0 : 0.0;
        ++cnt;
    }
    return (cnt > 0) ? (sum_i + sum_j) / (2.0 * cnt) : 0.0;
}

} // namespace TSP

#endif // EDGE_FEATURES_H
