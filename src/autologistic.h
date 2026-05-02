#ifndef AUTOLOGISTIC_H
#define AUTOLOGISTIC_H

// =============================================================================
// autologistic.h
//
// Autologistic edge classifier for TSP graph reduction.
//
// Background
// ----------
// A plain logistic regression (LR) classifier treats each edge (i,j) as
// independent.  In a TSP graph edges are spatially dependent: if edge (i,k)
// is in the optimal tour, then the edges incident to k are influenced.  The
// autologistic model captures this by adding an explicit spatial interaction
// feature f[12] alongside the existing structural features f[0..11].
//
// Feature f[12] — autologistic interaction
// -----------------------------------------
//   f[12](i,j) = ( Σ_{k≠i,j} p(i,k)  +  Σ_{k≠i,j} p(j,k) )
//                ─────────────────────────────────────────────
//                         2 · (n − 2)
//
// where p(i,k) is the current predicted probability that edge (i,k) is in
// the optimal tour.  Edges sharing vertex i or vertex j are called
// "spatial neighbours" of edge (i,j).
//
// At training time, the true labels y ∈ {0,1} are used in place of
// predicted probabilities (this is the supervised analogue).
//
// Mean-field inference
// --------------------
// Because f[12] depends on other edges' predictions, we use mean-field
// iteration at test time:
//
//   Pass 0:  f[12] = 0 for all edges         (cold start)
//   Pass t:  f[12](i,j) ← neighbourhood avg of p^{t-1}
//            re-predict → p^t
//   Repeat until max|p^t − p^{t-1}| < TOL  or  MAX_ITER reached.
//
// In practice convergence is reached in 2–4 passes.
//
// Interface
// ---------
//   AutologisticPredictor pred(model, n, num_features);
//   pred.run(X_base, edge_map, probs_table,    // X_base has f[0..11] filled
//            MAX_ITER, TOL);
//   // probs_table[i][j] now holds the converged probability for edge (i,j)
// =============================================================================

#include "logisticRegression.h"
#include <Eigen/Dense>
#include <vector>
#include <utility>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>

namespace TSP {

// -----------------------------------------------------------------------------
// AutologisticPredictor
//
// Wraps a trained LogisticRegression model and runs the mean-field iteration
// that updates the interaction feature f[12] until convergence.
//
// The caller is responsible for:
//   1. Building the base feature matrix X (columns 0..NUM_FEATURES-2, i.e.
//      all features except the last interaction column).
//   2. Providing a probs table initialised to 0.
//   3. After run(), reading probs[i][j] for the converged probability of
//      each edge.
// -----------------------------------------------------------------------------
class AutologisticPredictor {
public:
    // max_iter : upper bound on mean-field passes (default 5)
    // tol      : convergence threshold on max |Δp|    (default 1e-4)
    static constexpr int    DEFAULT_MAX_ITER = 100;
    static constexpr double DEFAULT_TOL      = 5e-4;

    // num_features : total feature count including f[12]
    //                must equal LogisticRegression's weight count − 1
    AutologisticPredictor(const LogisticRegression& model,
                          std::uint32_t             n,
                          int                       num_features)
        : model_(model), n_(n), num_features_(num_features) {}

    // -------------------------------------------------------------------------
    // run()
    //
    // Inputs
    //   X_base    : (num_samples × num_features) matrix with f[12] = 0.
    //               Column num_features-1 is the interaction slot — it will
    //               be overwritten each iteration.
    //   edge_map  : edge_map[k] = (i, j) for the k-th row of X_base.
    //               Upper-triangle only (i < j), same order used to build X.
    //
    // In/Out
    //   probs     : n×n symmetric probability table.
    //               Initialise to all-zeros before the first call.
    //               On return holds the converged probabilities.
    //
    // Parameters
    //   max_iter  : maximum mean-field iterations
    //   tol       : stop when max |Δp| < tol
    // -------------------------------------------------------------------------
    void run(Eigen::MatrixXd&                        X_base,
             const std::vector<std::pair<int,int>>&  edge_map,
             std::vector<std::vector<double>>&        probs,
             int    max_iter = DEFAULT_MAX_ITER,
             double tol      = DEFAULT_TOL) const
    {
        const int num_samples      = (int)edge_map.size();
        const int interaction_col  = num_features_ - 1; // index of f[12]

        for (int iter = 0; iter < max_iter; ++iter) {

            // -- Update interaction feature f[12] from previous probabilities --
            // iter == 0: interaction column stays 0 (cold start — probs are all zero).
            // iter >  0: update f[12] from the probabilities produced by the previous pass.
            if (iter > 0) {
                for (int k = 0; k < num_samples; ++k) {
                    auto [ei, ej] = edge_map[k];
                    X_base(k, interaction_col) =
                        compute_interaction((std::uint32_t)ei,
                                            (std::uint32_t)ej,
                                            probs);
                }
            }

            // -- Predict with updated features --
            Eigen::VectorXd pv = model_.predict_proba(X_base);

            // -- Measure convergence and write back --
            double max_delta = 0.0;
            for (int k = 0; k < num_samples; ++k) {
                int    ei    = edge_map[k].first;
                int    ej    = edge_map[k].second;
                double delta = std::fabs(pv(k) - probs[ei][ej]);
                if (delta > max_delta) max_delta = delta;
                probs[ei][ej] = pv(k);
                probs[ej][ei] = pv(k);
            }

            std::cout << "  [Autologistic] iter " << iter
                      << "  max_delta=" << std::fixed
                      << std::setprecision(6) << max_delta << "\n";

            if (iter > 0 && max_delta < tol) {
                std::cout << "  [Autologistic] converged at iteration "
                          << iter << "\n";
                break;
            }
        }
    }

private:
    // -------------------------------------------------------------------------
    // compute_interaction
    //
    // Computes f[12] for edge (i,j) given the current probability table:
    //
    //   f[12] = mean of p(i,k) for k ≠ i,j  +  mean of p(j,k) for k ≠ i,j
    //           ────────────────────────────────────────────────────────────
    //                                    2
    //
    // This is equivalent to the normalised sum across all shared-vertex
    // neighbours, and maps neatly into [0,1] regardless of graph size.
    // -------------------------------------------------------------------------
    double compute_interaction(std::uint32_t i,
                                std::uint32_t j,
                                const std::vector<std::vector<double>>& probs) const
    {
        double sum_i = 0.0, sum_j = 0.0;
        int    cnt   = 0;

        for (auto k = 0u; k < n_; ++k) {
            if (k == i || k == j) continue;
            sum_i += probs[i][k];
            sum_j += probs[j][k];
            ++cnt;
        }
        if (cnt == 0) return 0.0;
        return (sum_i + sum_j) / (2.0 * cnt);
    }

    const LogisticRegression& model_;
    std::uint32_t             n_;
    int                       num_features_;
};

} // namespace TSP

#endif // AUTOLOGISTIC_H
