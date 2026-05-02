#ifndef REDUCE_H
#define REDUCE_H

// =============================================================================
// reduce.h
//
// Builds a reduced candidate edge set for the CPLEX TSP solver.
//
// Pipeline (called in this order from main.cpp):
//   1. Reduce(graph, threshold, model_name, skip_sampling, top_k)
//      — constructor: runs multi-threaded random-restart sampling to get
//        a warm-start upper bound and the best incumbent tour.
//   2. removing_variables_logistic_regression()
//      — computes CBM, RBM, and nn_rank;
//      — loads AutologisticModel and runs mean-field inference;
//      — applies top-K soft safe screening;
//      — calls repair() to enforce connectivity and min-degree-2.
//
// Autologistic model
// ------------------
//   Defined in autologistic_model.h.  The AutologisticModel::predict() method
//   runs iterative mean-field inference, updating f[12] from neighbour
//   probabilities until convergence.
//
// Alpha-nearness
// --------------
//   Computed once in graph.cpp (compute_alpha_nearness) and exposed via
//   graph.get_alpha_nearness(i,j).  Used as feature f[11].
//
// Soft safe screening (top-K)
// ---------------------------
//   After the autologistic model converges, for each node i keep only the
//   K edges with the highest predicted probability.  This reduces the
//   candidate set from O(n²) to O(n·K).  Default K = 20.
//   Set K = 0 to fall back to the probability threshold instead.
// =============================================================================

#include "graph.h"
#include "edge_features.h"
#include "autologistic_model.h"
#include <Eigen/Dense>

#include <random>
#include <algorithm>
#include <iterator>
#include <iostream>
#include <numeric>
#include <vector>
#include <string>
#include <omp.h>

namespace TSP {

class Reduce {
    const Graph& g;

    // Thresholds for CBM/RBM standalone reducers (kept for compatibility)
    const float threshold_r = 0.5f;
    const float threshold_c = 0.0f;

    const std::string training_data_dir  = "../train_data/";
    const std::string training_model_name;

    // Probability threshold — used only when top_k == 0
    double lr_threshold = 0.80;

    // Top-K soft safe screening: keep K highest-probability edges per node.
    // K = 0  → fall back to lr_threshold instead.
    int top_k         = 30;

    const std::uint32_t sample_factor = 100;
    std::uint32_t sample_size = 0;
    std::vector<std::uint32_t> best_sol_sampling;
    double best_obj_sampling;

    std::vector<std::vector<float>> corr_xy;
    float min_cbm = 0.0f;

    std::vector<std::vector<float>> ranking_scores;
    float max_rbm = 0.0f;

    std::vector<std::vector<std::uint32_t>> nn_rank;

    std::vector<std::vector<bool>> predicted_value;
    std::uint64_t num_edge_left = 0;

    void multi_thread_sampling();
    void build_nn_rank();
    double tour_cost(const std::vector<std::uint32_t>& tour) const;
    std::vector<std::uint32_t> greedy_tour() const;

public:
    explicit Reduce(const Graph& g,
                    double             threshold    = 0.8,
                    const std::string& model_name   = "train_model",
                    bool               skip_sampling = false,
                    int                top_k         = 30);

    void set_top_k(int k) { top_k = k; }

    // Main reduction methods
    void compute_correlation_based_measure();
    void compute_ranking_based_measure();
    void removing_variables_rbm();
    void removing_variables_cbm();
    void removing_variables_logistic_regression();  // autologistic + top-K
    void repair();
    void compute_reduced_problem_size();

    // Accessors used by training.cpp (EdgeFeatureParams) and solver.cpp
    double        get_objective_value_sampling()  const { return best_obj_sampling; }
    bool          get_predicted_value(std::uint32_t i, std::uint32_t j) const
                      { return predicted_value[i][j]; }
    std::uint64_t get_reduced_problem_size()      const { return num_edge_left; }

    // CBM / RBM accessors (used by EdgeFeatureParams in training.cpp)
    const std::vector<std::vector<float>>& get_corr_xy()        const { return corr_xy; }
    const std::vector<std::vector<float>>& get_ranking_scores()  const { return ranking_scores; }
    float get_min_cbm()  const { return min_cbm; }
    float get_max_rbm()  const { return max_rbm; }

    // Legacy point accessors (kept for backward compatibility with solver.cpp)
    float get_cbm_value(std::uint32_t i, std::uint32_t j) const { return corr_xy[i][j]; }
    float get_rbm_value(std::uint32_t i, std::uint32_t j) const { return ranking_scores[i][j]; }

    const std::vector<std::uint32_t>& get_best_sol_sampling() const
        { return best_sol_sampling; }
    const std::vector<std::vector<std::uint32_t>>& get_nn_rank() const
        { return nn_rank; }
};

} // namespace TSP

#endif // REDUCE_H
