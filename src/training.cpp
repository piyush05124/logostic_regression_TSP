#include "training.h"
#include "reduce.h"
#include "edge_features.h"
#include "autologistic_model.h"

#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>

namespace TSP {

// =============================================================================
// build_nn_rank
// =============================================================================
std::vector<std::vector<std::uint32_t>>
Training::build_nn_rank(const Graph& g) const
{
    const auto n = g.size();
    std::vector<std::vector<std::uint32_t>> rank(n, std::vector<std::uint32_t>(n, 0));
    for (auto i = 0u; i < n; ++i) {
        std::vector<std::uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(),
            [&](std::uint32_t a, std::uint32_t b){
                return g.cost(i, a) < g.cost(i, b);
            });
        for (auto r = 0u; r < n; ++r)
            rank[i][order[r]] = r;
    }
    return rank;
}

// =============================================================================
// build_feature_matrix
//
// Builds X / y from a list of TSP instance files.
// Also returns the edge_map (row → (i,j)) and n (node count of last instance)
// so the autologistic training loop can update f[12] per-instance.
//
// Note: for a multi-file training set, edges from different instances are
// stacked in X.  The edge_map covers all rows.  n_out is the node count of
// the LAST instance loaded — used only for the interaction computation in
// single-file CV folds.  For full-dataset training, each instance's n is
// stored inside AutologisticModel::fit().
// =============================================================================
void Training::build_feature_matrix(
    const std::vector<std::string>&    files,
    Eigen::MatrixXd&                   X_out,
    Eigen::VectorXd&                   y_out,
    std::vector<std::pair<int,int>>&   edge_map_out,
    std::uint32_t&                     n_out) const
{
    std::vector<std::vector<double>> X_data;
    std::vector<double>              y_data;
    edge_map_out.clear();
    n_out = 0;

    int row_offset = 0;
    for (const auto& fname : files) {
        try {
            Graph  g(fname, input_dir);
            Reduce reduce(g, 0.3, "train_model", /*skip_sampling=*/true);
            reduce.compute_correlation_based_measure();
            reduce.compute_ranking_based_measure();
            auto       nn_rank = build_nn_rank(g);
            const auto n       = g.size();
            n_out = n;

            // Pre-compute label row sums: label_row_sum[i] = number of edges
            // incident to node i that are in the optimal tour.
            // Used to compute f[12] in O(1) per edge instead of O(n).
            std::vector<double> label_row_sum(n, 0.0);
            for (auto i = 0u; i < n; ++i)
                for (auto k = 0u; k < n; ++k)
                    if (k != i && g.get_optimal_value(i, k))
                        label_row_sum[i] += 1.0;

            EdgeFeatureParams p{
                reduce.get_corr_xy(),        reduce.get_min_cbm(),
                reduce.get_ranking_scores(), reduce.get_max_rbm(),
                nn_rank
            };

            for (auto i = 0u; i < n; ++i)
                for (auto j = i + 1; j < n; ++j) {
                    // f[12]: O(1) using pre-computed row sums.
                    // Exclude edge (i,j) itself from both sums.
                    double label_ij = g.get_optimal_value(i, j) ? 1.0 : 0.0;
                    double sum_i    = label_row_sum[i] - label_ij;
                    double sum_j    = label_row_sum[j] - label_ij;
                    double denom    = (n > 2) ? 2.0 * (double)(n - 2) : 1.0;
                    double interaction = std::max(0.0, std::min(1.0,
                                            (sum_i + sum_j) / denom));

                    y_data.push_back(g.get_optimal_value(i, j) ? 1.0 : 0.0);
                    X_data.push_back(make_edge_features(g, p, i, j, interaction));
                    edge_map_out.emplace_back((int)i, (int)j);
                }
            row_offset += (int)(n * (n - 1) / 2);
        } catch (const std::exception& e) {
            std::cerr << "  [SKIP training file] " << fname
                      << ": " << e.what() << "\n";
        }
    }

    const int m = (int)y_data.size();
    X_out.resize(m, NUM_FEATURES);
    y_out.resize(m);
    for (int i = 0; i < m; ++i) {
        y_out(i) = y_data[i];
        for (int k = 0; k < NUM_FEATURES; ++k)
            X_out(i, k) = X_data[i][k];
    }
}

// =============================================================================
// Constructor
// =============================================================================
Training::Training(std::vector<std::string> tf, std::string id)
    : training_files(std::move(tf)), input_dir(std::move(id)) {}

// =============================================================================
// construct_training_set
//
// Builds X_train / y_train from ALL training files and writes the CSV log.
// =============================================================================
void Training::construct_training_set()
{
    std::cout << "Constructing full training set from "
              << training_files.size() << " files...\n";

    {
        std::string cmd = "mkdir -p " + train_data_dir;
        if (system(cmd.c_str()) != 0)
            std::cerr << "Warning: could not create " << train_data_dir << "\n";
    }

    std::ofstream csv(train_data_dir + train_file_name, std::ios::trunc);
    if (!csv.is_open())
        std::cerr << "Warning: cannot open training CSV for writing\n";

    std::vector<std::vector<double>> X_data;
    std::vector<double>              y_data;
    long long pos_count = 0, neg_count = 0;

    for (const auto& fname : training_files) {
        try {
            Graph  g(fname, input_dir);
            Reduce reduce(g, 0.3, "train_model", /*skip_sampling=*/true);
            reduce.compute_correlation_based_measure();
            reduce.compute_ranking_based_measure();
            auto nn_rank = build_nn_rank(g);
            const auto n = g.size();

            // Pre-compute label row sums for O(1) f[12] interaction per edge
            std::vector<double> label_row_sum(n, 0.0);
            for (auto i = 0u; i < n; ++i)
                for (auto k = 0u; k < n; ++k)
                    if (k != i && g.get_optimal_value(i, k))
                        label_row_sum[i] += 1.0;

            EdgeFeatureParams p{
                reduce.get_corr_xy(),        reduce.get_min_cbm(),
                reduce.get_ranking_scores(), reduce.get_max_rbm(),
                nn_rank
            };

            for (auto i = 0u; i < n; ++i)
                for (auto j = i + 1; j < n; ++j) {
                    double label = g.get_optimal_value(i, j) ? 1.0 : 0.0;
                    if (label > 0.5) ++pos_count; else ++neg_count;

                    double label_ij = label;
                    double sum_i    = label_row_sum[i] - label_ij;
                    double sum_j    = label_row_sum[j] - label_ij;
                    double denom    = (n > 2) ? 2.0 * (double)(n - 2) : 1.0;
                    double interaction = std::max(0.0, std::min(1.0,
                                            (sum_i + sum_j) / denom));

                    auto f = make_edge_features(g, p, i, j, interaction);
                    X_data.push_back(f);
                    y_data.push_back(label);
                    if (csv.is_open()) {
                        csv << label;
                        for (int k = 0; k < NUM_FEATURES; ++k)
                            csv << "," << std::fixed << std::setprecision(6) << f[k];
                        csv << "\n";
                    }
                }
        } catch (const std::exception& e) {
            std::cerr << "  [SKIP training file] " << fname
                      << ": " << e.what() << "\n";
        }
    }

    const int m = (int)y_data.size();
    if (m == 0) {
        std::cerr << "ERROR: Training set is empty — all files missing or corrupt.\n";
        return;
    }
    X_train.resize(m, NUM_FEATURES);
    y_train.resize(m);
    for (int i = 0; i < m; ++i) {
        y_train(i) = y_data[i];
        for (int k = 0; k < NUM_FEATURES; ++k)
            X_train(i, k) = X_data[i][k];
    }
    std::cout << "Full set: " << m << " samples | "
              << pos_count << " pos | " << neg_count << " neg | "
              << "imbalance=" << (pos_count > 0 ? (double)neg_count/pos_count : 0)
              << "\n";
}

// =============================================================================
// generate_autologistic_model
//
// Full training pipeline:
//
// Step 1 — k-Fold CV (file-level splits)
//   For each fold: build X/y from fold files, train AutologisticModel with
//   iterative mean-field fitting, evaluate on held-out files.
//   File-level splitting prevents data leakage: edges from the same TSP
//   instance are correlated and must not span the train/val boundary.
//
// Step 2 — Final model on ALL files
//   Retrain AutologisticModel on all data.  Save weights to disk.
// =============================================================================
void Training::generate_autologistic_model()
{
    construct_training_set();

    if (y_train.size() == 0) {
        std::cerr << "Training aborted: training set is empty.\n";
        return;
    }

    long long pos = (long long)y_train.array().sum();
    long long neg = (long long)y_train.size() - pos;
    double positive_weight = (pos > 0) ? (double)neg / pos : 1.0;

    std::cout << "\nAutologistic model hyperparameters:"
              << "  gd_max_iter="  << AutologisticModel::GD_MAX_ITER
              << "  lr="           << AutologisticModel::GD_LR
              << "  lambda="       << AutologisticModel::GD_LAMBDA
              << "  patience="     << AutologisticModel::GD_PATIENCE
              << "  train_rounds=" << AutologisticModel::TRAIN_ROUNDS
              << "  cv_folds="     << CV_FOLDS
              << "  pos_weight="   << positive_weight << "\n";

    // ------------------------------------------------------------------
    // Step 1: k-Fold CV
    // ------------------------------------------------------------------
    std::cout << "\n=== Step 1: " << CV_FOLDS
              << "-Fold CV (file-level splits, autologistic) ===\n";

    const int n_files   = (int)training_files.size();
    const int fold_size = n_files / CV_FOLDS;
    std::vector<int> file_idx(n_files);
    std::iota(file_idx.begin(), file_idx.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(file_idx.begin(), file_idx.end(), rng);

    double sum_acc=0, sum_prec=0, sum_rec=0, sum_f1=0;

    for (int fold = 0; fold < CV_FOLDS; ++fold) {
        int val_start = fold * fold_size;
        int val_end   = (fold == CV_FOLDS - 1) ? n_files : val_start + fold_size;

        std::vector<std::string> fold_train_files, fold_val_files;
        for (int fi = 0; fi < n_files; ++fi) {
            int idx = file_idx[fi];
            if (fi >= val_start && fi < val_end)
                fold_val_files.push_back(training_files[idx]);
            else
                fold_train_files.push_back(training_files[idx]);
        }
        std::cout << "\nFold " << fold+1 << "/" << CV_FOLDS
                  << "  train=" << fold_train_files.size()
                  << "  val=" << fold_val_files.size() << " files\n";

        Eigen::MatrixXd Xtr, Xval;
        Eigen::VectorXd ytr, yval;
        std::vector<std::pair<int,int>> edge_map_tr, edge_map_val;
        std::uint32_t n_tr = 0, n_val = 0;

        build_feature_matrix(fold_train_files, Xtr, ytr, edge_map_tr, n_tr);
        build_feature_matrix(fold_val_files,   Xval, yval, edge_map_val, n_val);

        long long fp = (long long)ytr.array().sum();
        long long fn = (long long)ytr.size() - fp;
        double fold_pw = (fp > 0) ? (double)fn / fp : 1.0;

        // Train fold model with iterative mean-field
        AutologisticModel fold_model(NUM_FEATURES);
        fold_model.fit(Xtr, ytr, edge_map_tr, n_tr, fold_pw,
                       AutologisticModel::GD_LAMBDA, /*verbose=*/false);

        // Evaluate on held-out files using flat predict (f[12] already set)
        Eigen::VectorXd probs = fold_model.predict_proba_flat(Xval);

        int TP=0, FP=0, TN=0, FN=0;
        for (int i = 0; i < (int)yval.size(); ++i) {
            bool pred   = probs(i) >= 0.5;
            bool actual = yval(i)  >  0.5;
            if      ( pred &&  actual) ++TP;
            else if ( pred && !actual) ++FP;
            else if (!pred &&  actual) ++FN;
            else                       ++TN;
        }
        double acc  = (double)(TP+TN) / std::max(1, (int)yval.size());
        double prec = (TP+FP) > 0 ? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN) > 0 ? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec) > 0 ? 2.0*prec*rec/(prec+rec) : 0.0;
        sum_acc += acc; sum_prec += prec; sum_rec += rec; sum_f1 += f1;

        std::cout << "  val  acc=" << acc
                  << "  prec=" << prec << "  rec=" << rec << "  F1=" << f1
                  << "  (TP=" << TP << " FP=" << FP
                  << " TN=" << TN << " FN=" << FN << ")\n";
    }
    std::cout << "\n--- CV Mean ---"
              << "  acc="  << sum_acc/CV_FOLDS
              << "  prec=" << sum_prec/CV_FOLDS
              << "  rec="  << sum_rec/CV_FOLDS
              << "  F1="   << sum_f1/CV_FOLDS << "\n";

    // ------------------------------------------------------------------
    // Step 2: Final model on ALL files
    // ------------------------------------------------------------------
    std::cout << "\n=== Step 2: Final AutologisticModel on all "
              << training_files.size() << " files ===\n";

    // Build edge_map for full training set
    std::vector<std::pair<int,int>> full_edge_map;
    std::uint32_t full_n = 0;
    {
        // Re-use X_train already built by construct_training_set().
        // We need to rebuild edge_map to match its rows.
        int row = 0;
        for (const auto& fname : training_files) {
            try {
                Graph g(fname, input_dir);
                const auto n = g.size();
                full_n = n;
                for (auto i = 0u; i < n; ++i)
                    for (auto j = i + 1; j < n; ++j)
                        full_edge_map.emplace_back((int)i, (int)j);
            } catch (...) {}
        }
    }

    AutologisticModel final_model(NUM_FEATURES);
    final_model.fit(X_train, y_train, full_edge_map, full_n,
                    positive_weight, AutologisticModel::GD_LAMBDA,
                    /*verbose=*/true);

    final_model.save(train_data_dir + train_model_name);
}

} // namespace TSP
