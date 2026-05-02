#ifndef TRAINING_H
#define TRAINING_H

// =============================================================================
// training.h
//
// Trains the AutologisticModel for TSP edge prediction.
//
// The training pipeline uses iterative mean-field fitting:
//   Round 0: fit on f[0..11] + supervised f[12] (ground-truth label avg)
//   Round r: update f[12] from predicted probs, refit — same loop used at
//            inference time, closing the training/inference gap
//
// See autologistic_model.h for the full model description.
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
#include <cmath>

namespace TSP { class Reduce; }

namespace TSP {

class Training {
    std::vector<std::string> training_files;
    std::string input_dir;
    std::string train_data_dir   = "../train_data/";
    std::string train_model_name = "train_model";
    std::string train_file_name  = "train_data.csv";

    static constexpr int NUM_FEATURES = NUM_EDGE_FEATURES;  // 13
    static constexpr int CV_FOLDS     = 5;

    Eigen::MatrixXd X_train;
    Eigen::VectorXd y_train;

    std::vector<std::vector<std::uint32_t>> build_nn_rank(const Graph& g) const;

    // Builds X / y from a list of files.
    // edge_map_out receives the (i,j) index for each row of X — needed for
    // the autologistic interaction update during training.
    void build_feature_matrix(
        const std::vector<std::string>&    files,
        Eigen::MatrixXd&                   X_out,
        Eigen::VectorXd&                   y_out,
        std::vector<std::pair<int,int>>&   edge_map_out,
        std::uint32_t&                     n_out) const;

public:
    explicit Training(std::vector<std::string> training_files,
                      std::string input_dir);

    void construct_training_set();

    // Trains the AutologisticModel with iterative mean-field fitting
    // and k-fold cross-validation.
    void generate_autologistic_model();

    void set_model_name(const std::string& name) { train_model_name = name; }

    static constexpr int get_num_features() { return NUM_FEATURES; }
};

} // namespace TSP

#endif // TRAINING_H
