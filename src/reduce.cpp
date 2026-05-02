#include "reduce.h"
#include "training.h"
#include "edge_features.h"
#include "autologistic_model.h"

#include <cmath>
#include <limits>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <utility>
#include <numeric>
#include <algorithm>
#include <omp.h>

namespace TSP {

// =============================================================================
// Constructor
// =============================================================================
Reduce::Reduce(const Graph& g, double threshold,
               const std::string& model_name, bool skip_sampling, int top_k)
    : g{g}
    , training_model_name{model_name}   // declared before lr_threshold in the class
    , lr_threshold{threshold}
    , top_k{top_k}
{
    best_obj_sampling = std::numeric_limits<double>::max();
    if (!skip_sampling)
        multi_thread_sampling();
}

// =============================================================================
// tour_cost
// =============================================================================
double Reduce::tour_cost(const std::vector<std::uint32_t>& tour) const {
    const auto n = tour.size();
    double cost  = 0.0;
    for (auto i = 0u; i < n - 1; ++i)
        cost += g.cost(tour[i], tour[i + 1]);
    cost += g.cost(tour[n - 1], tour[0]);
    return cost;
}

// =============================================================================
// greedy_tour — nearest-neighbour construction heuristic
// =============================================================================
std::vector<std::uint32_t> Reduce::greedy_tour() const {
    const auto n = g.size();
    std::vector<bool>         visited(n, false);
    std::vector<std::uint32_t> tour;
    tour.reserve(n);

    std::uint32_t cur = 0;
    visited[cur] = true;
    tour.push_back(cur);

    for (auto step = 1u; step < n; ++step) {
        double        best = std::numeric_limits<double>::max();
        std::uint32_t nxt  = 0;
        for (auto j = 0u; j < n; ++j)
            if (!visited[j] && g.cost(cur, j) < best) { best = g.cost(cur, j); nxt = j; }
        visited[nxt] = true;
        tour.push_back(nxt);
        cur = nxt;
    }
    return tour;
}

// =============================================================================
// multi_thread_sampling — parallel random-restart tour sampling
// =============================================================================
void Reduce::multi_thread_sampling() {
    const auto n = g.size();
    if (n < 2) {
        sample_size       = 0;
        best_obj_sampling = std::numeric_limits<double>::max();
        return;
    }

    sample_size = (std::uint32_t)std::max(
        (std::uint64_t)1,
        std::min((std::uint64_t)500,
                 (std::uint64_t)n * (n-1) / 2 / sample_factor));

    best_obj_sampling = std::numeric_limits<double>::max();
    best_sol_sampling.clear();

    // Seed with greedy tour
    {
        auto tour = greedy_tour();
        double c  = tour_cost(tour);
        if (c < best_obj_sampling) { best_obj_sampling = c; best_sol_sampling = tour; }
    }

    std::vector<std::uint32_t> base(n);
    std::iota(base.begin(), base.end(), 0u);

#pragma omp parallel
    {
        std::mt19937 rng(std::random_device{}() ^
                         static_cast<uint32_t>(omp_get_thread_num()));
        std::vector<std::uint32_t> tour = base;
        double local_best = std::numeric_limits<double>::max();
        std::vector<std::uint32_t> local_sol;

#pragma omp for schedule(dynamic, 4)
        for (int s = 0; s < (int)sample_size; ++s) {
            std::shuffle(tour.begin(), tour.end(), rng);
            double c = tour_cost(tour);
            if (c < local_best) { local_best = c; local_sol = tour; }
        }
#pragma omp critical
        if (local_best < best_obj_sampling) {
            best_obj_sampling = local_best;
            best_sol_sampling = local_sol;
        }
    }
}

// =============================================================================
// build_nn_rank — nn_rank[i][j] = rank of j in i's neighbour list
// =============================================================================
void Reduce::build_nn_rank() {
    const auto n = g.size();
    nn_rank.assign(n, std::vector<std::uint32_t>(n, 0u));
    for (auto i = 0u; i < n; ++i) {
        std::vector<std::uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(),
            [&](std::uint32_t a, std::uint32_t b){ return g.cost(i,a) < g.cost(i,b); });
        for (auto r = 0u; r < n; ++r)
            nn_rank[i][order[r]] = r;
    }
}

// =============================================================================
// compute_correlation_based_measure (CBM)
// =============================================================================
void Reduce::compute_correlation_based_measure() {
    const auto n = g.size();
    corr_xy.assign(n, std::vector<float>(n, 0.0f));
    float global_min = std::numeric_limits<float>::max();

    // Parallelise the outer loop — each (i,j) pair is independent.
    // reduction(min:global_min) collects the per-thread minimum safely.
    #pragma omp parallel for schedule(dynamic, 4) reduction(min:global_min)
    for (auto i = 0u; i < n; ++i) {
        for (auto j = i + 1; j < n; ++j) {
            double sum_x=0, sum_y=0, sum_xy=0, sum_x2=0, sum_y2=0;
            int cnt = 0;
            for (auto k = 0u; k < n; ++k) {
                if (k == i || k == j) continue;
                double xi = g.cost(i,k), yj = g.cost(j,k);
                sum_x += xi; sum_y += yj; sum_xy += xi*yj;
                sum_x2 += xi*xi; sum_y2 += yj*yj; ++cnt;
            }
            float corr = 0.0f;
            if (cnt > 1) {
                double num = cnt*sum_xy - sum_x*sum_y;
                double den = std::sqrt((cnt*sum_x2 - sum_x*sum_x) *
                                       (cnt*sum_y2 - sum_y*sum_y));
                corr = (den > 1e-9) ? (float)(num/den) : 0.0f;
            }
            corr_xy[i][j] = corr_xy[j][i] = corr;
            if (corr < global_min) global_min = corr;
        }
    }
    min_cbm = (std::fabs(global_min) < 1e-9f) ? 1.0f : global_min;
}

// =============================================================================
// compute_ranking_based_measure (RBM)
// =============================================================================
void Reduce::compute_ranking_based_measure() {
    const auto n = g.size();
    if (nn_rank.empty()) build_nn_rank();
    ranking_scores.assign(n, std::vector<float>(n, 0.0f));
    max_rbm = 0.0f;

    for (auto i = 0u; i < n; ++i)
        for (auto j = i + 1; j < n; ++j) {
            float s = 1.0f / (float)(nn_rank[i][j] + nn_rank[j][i] + 1);
            ranking_scores[i][j] = ranking_scores[j][i] = s;
            if (s > max_rbm) max_rbm = s;
        }
    if (max_rbm < 1e-9f) max_rbm = 1.0f;
}

// =============================================================================
// removing_variables_cbm — standalone CBM-only reducer
// =============================================================================
void Reduce::removing_variables_cbm() {
    compute_correlation_based_measure();
    const auto n = g.size();
    predicted_value.assign(n, std::vector<bool>(n, false));
    for (auto i = 0u; i < n; ++i)
        for (auto j = 0u; j < n; ++j) {
            if (i == j) continue;
            float norm = (min_cbm != 0.0f) ? corr_xy[i][j] / min_cbm : 0.0f;
            predicted_value[i][j] = (norm >= threshold_c);
        }
    repair();
    compute_reduced_problem_size();
}

// =============================================================================
// removing_variables_rbm — standalone RBM-only reducer
// =============================================================================
void Reduce::removing_variables_rbm() {
    compute_ranking_based_measure();
    const auto n = g.size();
    predicted_value.assign(n, std::vector<bool>(n, false));
    float thr = threshold_r * max_rbm;
    for (auto i = 0u; i < n; ++i)
        for (auto j = 0u; j < n; ++j) {
            if (i == j) continue;
            predicted_value[i][j] = (ranking_scores[i][j] >= thr);
        }
    repair();
    compute_reduced_problem_size();
}

// =============================================================================
// removing_variables_logistic_regression
//
// Loads the AutologisticModel saved by training.cpp and runs its iterative
// mean-field inference.  The model handles both the feature update (f[12])
// and the probability convergence loop internally.
//
// Steps:
//   1. Compute CBM, RBM, nn_rank (feature prerequisites).
//   2. Load AutologisticModel weights from disk.
//   3. Build base feature matrix X (f[0..11], f[12] = 0 initially).
//   4. AutologisticModel::predict() runs mean-field iteration internally,
//      using the row-sum O(n²) trick for the interaction update.
//   5. Top-K soft safe screening: keep K highest-prob edges per node.
//   6. repair() enforces connectivity and min-degree-2.
// =============================================================================
void Reduce::removing_variables_logistic_regression() {
    std::cout << "Problem reduction — AutologisticModel (top-K=" << top_k << ")\n";

    compute_correlation_based_measure();
    compute_ranking_based_measure();
    if (nn_rank.empty()) build_nn_rank();

    const auto n            = g.size();
    const int  num_features = Training::get_num_features();   // 13
    const int  num_samples  = (int)(n * (n - 1) / 2);

    // -- Load AutologisticModel --
    AutologisticModel alm(num_features);
    try {
        alm.load(training_data_dir + training_model_name);
    } catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what()
                  << " — keeping all edges.\n";
        predicted_value.assign(n, std::vector<bool>(n, true));
        for (auto i = 0u; i < n; ++i) predicted_value[i][i] = false;
        compute_reduced_problem_size();
        return;
    }

    // -- Build edge index map (upper triangle) --
    std::vector<std::pair<int,int>> edge_map;
    edge_map.reserve(num_samples);
    for (auto i = 0u; i < n; ++i)
        for (auto j = i + 1; j < n; ++j)
            edge_map.emplace_back((int)i, (int)j);

    // -- Build base feature matrix (f[12] = 0, cold start) --
    EdgeFeatureParams params{ corr_xy, min_cbm, ranking_scores, max_rbm, nn_rank };
    Eigen::MatrixXd X(num_samples, num_features);
    for (int k = 0; k < num_samples; ++k) {
        auto [ei, ej] = edge_map[k];
        auto f = make_edge_features(g, params,
                                    (std::uint32_t)ei, (std::uint32_t)ej,
                                    /*interaction=*/0.0);
        for (int c = 0; c < num_features; ++c)
            X(k, c) = f[c];
    }

    // -- AutologisticModel::predict() — mean-field inference with row-sum O(n²) --
    std::vector<std::vector<double>> probs = alm.predict(X, edge_map, n);

    // -- Top-K soft safe screening --
    predicted_value.assign(n, std::vector<bool>(n, false));

    if (top_k > 0) {
        const int K = std::min(top_k, (int)n - 1);
        for (auto i = 0u; i < n; ++i) {
            std::vector<std::pair<double, std::uint32_t>> plist;
            plist.reserve(n - 1);
            for (auto j = 0u; j < n; ++j) {
                if (j == i) continue;
                plist.emplace_back(probs[i][j], j);
            }
            if ((int)plist.size() > K) {
                std::partial_sort(plist.begin(), plist.begin() + K, plist.end(),
                    [](const auto& a, const auto& b){ return a.first > b.first; });
                plist.resize(K);
            }
            for (auto& [p, j] : plist) {
                predicted_value[i][j] = true;
                predicted_value[j][i] = true;
            }
        }
        std::cout << "  Top-K screening: K=" << K << " per node\n";
    } else {
        for (int k = 0; k < num_samples; ++k) {
            int ei = edge_map[k].first, ej = edge_map[k].second;
            bool keep = probs[ei][ej] >= lr_threshold;
            predicted_value[ei][ej] = keep;
            predicted_value[ej][ei] = keep;
        }
        std::cout << "  Threshold screening: thr=" << lr_threshold << "\n";
    }

    repair();
    compute_reduced_problem_size();
    std::cout << "Reduction complete. Edges kept: " << num_edge_left << "\n";
}

// =============================================================================
// repair
//
// Enforces two properties needed for a Hamiltonian cycle to exist:
//   (A) CONNECTIVITY  — single connected component
//   (B) MIN-DEGREE 2  — every node has at least 2 incident kept edges
//
// Phase 1 — connectivity: repeatedly find the cheapest cross-component edge
//           and add it until the graph is connected (Kruskal-style bridge).
// Phase 2 — degree: for any node with degree < 2, force-add its two
//           cheapest neighbours.  Loop until stable (cascading fix).
// =============================================================================
void Reduce::repair() {
    const auto n = g.size();
    if (predicted_value.empty()) return;

    // BFS component labelling
    auto find_components = [&]() -> std::vector<int> {
        std::vector<int> comp(n, -1);
        int next_id = 0;
        for (auto start = 0u; start < n; ++start) {
            if (comp[start] != -1) continue;
            std::vector<std::uint32_t> queue;
            queue.push_back(start);
            comp[start] = next_id;
            for (std::size_t qi = 0; qi < queue.size(); ++qi) {
                auto cur = queue[qi];
                for (auto nb = 0u; nb < n; ++nb)
                    if (nb != cur && predicted_value[cur][nb] && comp[nb] == -1) {
                        comp[nb] = next_id;
                        queue.push_back(nb);
                    }
            }
            ++next_id;
        }
        return comp;
    };

    // Phase 1: connectivity
    while (true) {
        std::vector<int> comp  = find_components();
        int              ncomp = *std::max_element(comp.begin(), comp.end()) + 1;
        if (ncomp == 1) break;

        double best_cost = std::numeric_limits<double>::max();
        std::uint32_t best_i = 0, best_j = 1;
        for (auto i = 0u; i < n; ++i)
            for (auto j = i + 1; j < n; ++j)
                if (comp[i] != comp[j] && g.cost(i,j) < best_cost) {
                    best_cost = g.cost(i,j); best_i = i; best_j = j;
                }
        predicted_value[best_i][best_j] = true;
        predicted_value[best_j][best_i] = true;
    }

    // Phase 2: min-degree
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto i = 0u; i < n; ++i) {
            int kept = 0;
            for (auto j = 0u; j < n; ++j)
                if (i != j && predicted_value[i][j]) ++kept;
            if (kept < 2) {
                // Sort all neighbours by ascending edge cost
                std::vector<std::uint32_t> order(n);
                std::iota(order.begin(), order.end(), 0u);
                std::sort(order.begin(), order.end(),
                    [&](std::uint32_t a, std::uint32_t b){
                        return g.cost(i,a) < g.cost(i,b);
                    });
                // Add cheapest neighbours until degree reaches 2.
                // Only count neighbours that are actually NEW additions —
                // already-kept edges do not count toward the "added" target.
                int need = 2 - kept;   // number of NEW edges still required
                for (auto j : order) {
                    if (j == i) continue;
                    if (!predicted_value[i][j]) {
                        predicted_value[i][j] = true;
                        predicted_value[j][i] = true;
                        changed = true;
                        if (--need == 0) break;
                    }
                }
            }
        }
    }
}

// =============================================================================
// compute_reduced_problem_size
// =============================================================================
void Reduce::compute_reduced_problem_size() {
    const auto n = g.size();
    num_edge_left = 0;
    for (auto i = 0u; i < n; ++i)
        for (auto j = i + 1; j < n; ++j)
            if (predicted_value[i][j]) ++num_edge_left;
    num_edge_left *= 2;   // directed count
}

} // namespace TSP
