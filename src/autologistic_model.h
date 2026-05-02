#ifndef AUTOLOGISTIC_MODEL_H
#define AUTOLOGISTIC_MODEL_H

// =============================================================================
// autologistic_model.h  —  AutologisticModel for TSP edge prediction
//
// Performance optimisations applied:
//
//  1. X_intercept built ONCE per round (not per GD iteration).
//     Original: add_intercept() called inside every GD iteration (2× per iter),
//     allocating and copying a 541 KB matrix ~40 000 times during training.
//     Fix: build X_intercept once per round, pass it into gd_fit().
//
//  2. Weighted residual uses Eigen array operations (no intermediate VectorXd).
//     Avoids one heap allocation per gradient step.
//
//  3. Loss check reuses X_intercept * theta from the main loop (no second
//     sigmoid call — h is already computed for the gradient step).
//
//  4. Row sums for the interaction update computed with Eigen rowwise().sum()
//     instead of a manual nested loop — uses SIMD automatically.
//
//  5. prob_table stored as Eigen::MatrixXd for cache-friendly access and
//     vectorised row-sum computation.
//
//  6. Predict: X_intercept built once outside the pass loop (only f[12] column
//     changes between passes; the rest of X never changes during inference).
// =============================================================================

#include <Eigen/Dense>
#include <vector>
#include <utility>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <cstdint>

namespace TSP {

class AutologisticModel {
public:
    // ---- Hyperparameters ----
    // inline static constexpr avoids ODR linker errors under LTO.
    inline static constexpr int    GD_MAX_ITER  = 10000;
    inline static constexpr double GD_LR        = 0.01;   // was 0.1 — lower for stable convergence
    inline static constexpr double GD_LAMBDA    = 0.01;
    inline static constexpr double GD_TOL       = 1e-6;   // was 1e-5 — tighter stopping criterion
    inline static constexpr int    GD_PATIENCE  = 20;     // was 10 — more patience before early stop
    inline static constexpr int    GD_CHECK     = 200;    // was 500 — check loss more frequently

    inline static constexpr int    TRAIN_ROUNDS = 50;     // was 10 — more rounds for f[12] to flip sign
    inline static constexpr double TRAIN_TOL    = 1e-3;   // convergence threshold on max|Δtheta|

    inline static constexpr int    INFER_PASSES = 5;
    inline static constexpr double INFER_TOL    = 1e-4;

    explicit AutologisticModel(int num_features)
        : num_features_(num_features)
        , theta_(Eigen::VectorXd::Zero(num_features + 1))
        , fitted_(false)
    {}

    // =========================================================================
    // fit()  —  iterative mean-field training
    // =========================================================================
    void fit(Eigen::MatrixXd&                       X_base,
             const Eigen::VectorXd&                 y,
             const std::vector<std::pair<int,int>>& edge_map,
             std::uint32_t                          n,
             double                                 positive_weight = 1.0,
             double                                 lambda          = GD_LAMBDA,
             bool                                   verbose         = true)
    {
        if (y.size() == 0) {
            std::cerr << "AutologisticModel::fit() — empty training set.\n";
            return;
        }

        const int num_samples     = (int)edge_map.size();
        const int interaction_col = num_features_ - 1;  // index of f[12] in X_base

        // Derive true max node index from edge_map — handles multi-file training
        // where the passed n is only the last file's count.
        int n_actual = (int)n;
        for (const auto& [ei, ej] : edge_map)
            n_actual = std::max(n_actual, std::max(ei, ej) + 1);

        std::cout << "  [AutologisticModel] mean-field training  rounds="
                  << TRAIN_ROUNDS << "\n";

        Eigen::VectorXd prev_theta = theta_;

        for (int round = 0; round < TRAIN_ROUNDS; ++round) {

            // ------------------------------------------------------------------
            // Update interaction feature f[12]
            //
            // Round 0: X_base already has supervised f[12] (ground-truth avg).
            // Round r>0: recompute f[12] from predicted probabilities using the
            //            row-sum trick (O(n²) total, O(1) per edge).
            // ------------------------------------------------------------------
            if (round > 0) {
                Eigen::VectorXd p = sigmoid(add_intercept_fast(X_base) * theta_);

                // Store probs in an n_actual×n_actual Eigen matrix for vectorised
                // rowwise sum — faster than a manual nested loop.
                Eigen::MatrixXd prob_mat =
                    Eigen::MatrixXd::Zero(n_actual, n_actual);
                for (int k = 0; k < num_samples; ++k) {
                    int ei = edge_map[k].first, ej = edge_map[k].second;
                    prob_mat(ei, ej) = p(k);
                    prob_mat(ej, ei) = p(k);
                }

                // Row sums in one vectorised call
                Eigen::VectorXd row_sum = prob_mat.rowwise().sum();

                const double denom = 2.0 * std::max(1, n_actual - 2);
                for (int k = 0; k < num_samples; ++k) {
                    int ei = edge_map[k].first, ej = edge_map[k].second;
                    double interaction =
                        (row_sum(ei) - prob_mat(ei, ej)
                       + row_sum(ej) - prob_mat(ej, ei))
                        / denom;
                    X_base(k, interaction_col) = interaction;
                }
            }

            // ------------------------------------------------------------------
            // Gradient descent for this round.
            //
            // KEY OPTIMISATION: build X_intercept (the bias-prepended matrix)
            // ONCE here, outside the GD loop.  X_base only changes between
            // rounds — not between iterations — so there is no need to call
            // add_intercept() inside every GD step.
            // ------------------------------------------------------------------
            Eigen::MatrixXd X_int = add_intercept_fast(X_base);  // built once

            bool is_last = (round == TRAIN_ROUNDS - 1);
            gd_fit(X_int, y, positive_weight, lambda,
                   is_last ? verbose : false);

            double max_delta      = (theta_ - prev_theta).cwiseAbs().maxCoeff();
            double w_interaction  = theta_(num_features_);

            std::cout << "  [AutologisticModel] round " << round
                      << "  max|Δtheta|=" << std::fixed << std::setprecision(6)
                      << max_delta
                      << "  w[f12]=" << std::setprecision(4) << w_interaction
                      << "\n";

            if (round > 0 && max_delta < TRAIN_TOL) {
                std::cout << "  [AutologisticModel] training converged at round "
                          << round << "\n";
                break;
            }
            prev_theta = theta_;
        }

        fitted_ = true;
    }

    // =========================================================================
    // predict()  —  iterative mean-field inference
    // =========================================================================
    std::vector<std::vector<double>>
    predict(Eigen::MatrixXd&                       X_base,
            const std::vector<std::pair<int,int>>& edge_map,
            std::uint32_t                          n) const
    {
        if (!fitted_)
            throw std::runtime_error(
                "AutologisticModel: call fit() or load() before predict().");

        const int num_samples     = (int)edge_map.size();
        const int interaction_col = num_features_ - 1;

        std::vector<std::vector<double>> probs(n, std::vector<double>(n, 0.0));

        // KEY OPTIMISATION: build X_intercept once outside the pass loop.
        // Only column interaction_col of X_base changes between passes;
        // add_intercept_fast() prepends a ones column, so we can update just
        // that column in X_int (col interaction_col + 1) after each pass.
        Eigen::MatrixXd X_int = add_intercept_fast(X_base);  // built once

        for (int pass = 0; pass < INFER_PASSES; ++pass) {

            if (pass > 0) {
                // Compute row sums with Eigen (vectorised)
                Eigen::MatrixXd prob_mat =
                    Eigen::MatrixXd::Zero(n, n);
                for (int k = 0; k < num_samples; ++k) {
                    int ei = edge_map[k].first, ej = edge_map[k].second;
                    prob_mat(ei, ej) = probs[ei][ej];
                    prob_mat(ej, ei) = probs[ei][ej];
                }
                Eigen::VectorXd row_sum = prob_mat.rowwise().sum();

                const double denom = 2.0 * std::max(1, (int)n - 2);
                for (int k = 0; k < num_samples; ++k) {
                    int ei = edge_map[k].first, ej = edge_map[k].second;
                    double interaction =
                        (row_sum(ei) - prob_mat(ei, ej)
                       + row_sum(ej) - prob_mat(ej, ei))
                        / denom;
                    // Update only the interaction column in X_int directly
                    // (col interaction_col + 1 because bias is col 0)
                    X_int(k, interaction_col + 1) = interaction;
                }
            }

            // Matrix-vector multiply — Eigen uses BLAS internally
            Eigen::VectorXd pv = sigmoid(X_int * theta_);

            double max_delta = 0.0;
            for (int k = 0; k < num_samples; ++k) {
                int    ei    = edge_map[k].first;
                int    ej    = edge_map[k].second;
                double delta = std::fabs(pv(k) - probs[ei][ej]);
                if (delta > max_delta) max_delta = delta;
                probs[ei][ej] = pv(k);
                probs[ej][ei] = pv(k);
            }

            std::cout << "  [AutologisticModel] infer pass " << pass
                      << "  max_delta=" << std::fixed
                      << std::setprecision(6) << max_delta << "\n";

            if (pass > 0 && max_delta < INFER_TOL) {
                std::cout << "  [AutologisticModel] inference converged at pass "
                          << pass << "\n";
                break;
            }
        }

        return probs;
    }

    // =========================================================================
    // save() / load()
    // =========================================================================
    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out)
            throw std::runtime_error(
                "AutologisticModel::save() — cannot open: " + path);
        Eigen::Index sz = theta_.size();
        out.write(reinterpret_cast<const char*>(&sz),           sizeof(sz));
        out.write(reinterpret_cast<const char*>(theta_.data()), sz * sizeof(double));
        std::cout << "  [AutologisticModel] saved " << sz
                  << " weights to: " << path << "\n";
    }

    void load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error(
                "AutologisticModel::load() — cannot open: " + path);
        Eigen::Index sz;
        in.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        if (sz != (Eigen::Index)(num_features_ + 1)) {
            throw std::runtime_error(
                "AutologisticModel::load() — model has " + std::to_string(sz)
                + " weights, expected " + std::to_string(num_features_ + 1)
                + ". Wrong model file?");
        }
        theta_.resize(sz);
        in.read(reinterpret_cast<char*>(theta_.data()), sz * sizeof(double));
        fitted_ = true;
        std::cout << "  [AutologisticModel] loaded " << sz
                  << " weights from: " << path << "\n";
    }

    bool fitted() const { return fitted_; }

    const Eigen::VectorXd& get_theta() const { return theta_; }
    void set_theta(const Eigen::VectorXd& t) { theta_ = t; fitted_ = true; }

    // =========================================================================
    // evaluate()  —  classification metrics at given threshold
    // =========================================================================
    struct Metrics { double accuracy, precision, recall, f1; };

    Metrics evaluate(const Eigen::VectorXd& y_true,
                     const Eigen::VectorXd& probs,
                     double threshold = 0.80) const
    {
        int TP=0, FP=0, TN=0, FN=0;
        for (int i = 0; i < (int)y_true.size(); ++i) {
            bool pred   = probs(i) >= threshold;
            bool actual = y_true(i) > 0.5;
            if      ( pred &&  actual) ++TP;
            else if ( pred && !actual) ++FP;
            else if (!pred &&  actual) ++FN;
            else                       ++TN;
        }
        double acc  = (double)(TP+TN) / std::max(1, (int)y_true.size());
        double prec = (TP+FP) > 0 ? (double)TP/(TP+FP) : 0.0;
        double rec  = (TP+FN) > 0 ? (double)TP/(TP+FN) : 0.0;
        double f1   = (prec+rec) > 0 ? 2.0*prec*rec/(prec+rec) : 0.0;
        return {acc, prec, rec, f1};
    }

    // Flat predict — used for CV fold evaluation where f[12] is already set
    Eigen::VectorXd predict_proba_flat(const Eigen::MatrixXd& X) const {
        if (!fitted_)
            throw std::runtime_error("AutologisticModel: not fitted.");
        return sigmoid(add_intercept_fast(X) * theta_);
    }

private:
    int             num_features_;
    Eigen::VectorXd theta_;
    bool            fitted_;

    // ---- Helpers ----

    Eigen::VectorXd sigmoid(const Eigen::VectorXd& z) const {
        return 1.0 / (1.0 + (-z.array()).exp());
    }

    // Prepend a column of ones to X — produces the (m × F+1) design matrix.
    // Called once per round (not per GD iteration).
    Eigen::MatrixXd add_intercept_fast(const Eigen::MatrixXd& X) const {
        Eigen::MatrixXd out(X.rows(), X.cols() + 1);
        out.col(0).setOnes();
        out.rightCols(X.cols()) = X;
        return out;
    }

    double cost_function(const Eigen::VectorXd& h,
                         const Eigen::VectorXd& y,
                         double positive_weight,
                         double lambda) const
    {
        const double eps = 1e-15;
        Eigen::ArrayXd hc   = h.array().min(1.0 - eps).max(eps);
        Eigen::ArrayXd term = -positive_weight * y.array() * hc.log()
                              - (1.0 - y.array()) * (1.0 - hc).log();
        double data_loss = term.mean();
        double reg_loss  = 0.0;
        if (lambda > 0.0 && theta_.size() > 1)
            reg_loss = lambda * theta_.tail(theta_.size()-1).squaredNorm()
                       / (2.0 * y.size());
        return data_loss + reg_loss;
    }

    // =========================================================================
    // gd_fit()  —  single-round gradient descent with early stopping
    //
    // Accepts the pre-built X_int (bias already prepended) to avoid
    // rebuilding it on every call.  X_int is constant within a round —
    // only theta_ changes.
    // =========================================================================
    void gd_fit(const Eigen::MatrixXd& X_int,   // bias already prepended
                const Eigen::VectorXd& y,
                double positive_weight,
                double lambda,
                bool   verbose)
    {
        const int m = (int)y.size();

        // Per-sample class weights — built once per round call
        Eigen::VectorXd w = Eigen::VectorXd::Ones(m);
        for (int i = 0; i < m; ++i)
            if (y(i) > 0.5) w(i) = positive_weight;

        double best_loss  = std::numeric_limits<double>::max();
        int    no_improve = 0;
        int    stopped_at = GD_MAX_ITER;

        for (int iter = 0; iter < GD_MAX_ITER; ++iter) {

            // h = sigmoid(X_int * theta_)  — single matrix-vector multiply
            Eigen::VectorXd h = sigmoid(X_int * theta_);

            // Weighted gradient — Eigen array ops avoid intermediate allocations
            Eigen::VectorXd grad =
                (X_int.transpose() *
                 (w.array() * (h - y).array()).matrix()) / m;

            // L2 regularisation (skip bias term at index 0)
            if (lambda > 0.0 && theta_.size() > 1)
                grad.tail(theta_.size()-1) +=
                    (lambda / m) * theta_.tail(theta_.size()-1);

            theta_ -= GD_LR * grad;

            // Early stopping check every GD_CHECK iterations
            if ((iter + 1) % GD_CHECK == 0) {
                // Reuse h from this iteration for the loss (no second sigmoid call)
                double loss = cost_function(h, y, positive_weight, lambda);

                if (verbose) {
                    auto met = evaluate(y, h, 0.5);
                    std::cout << "    iter=" << (iter+1)
                              << "  loss=" << loss
                              << "  acc="  << met.accuracy
                              << "  prec=" << met.precision
                              << "  rec="  << met.recall
                              << "  F1="   << met.f1 << "\n";
                }

                if ((best_loss - loss) < GD_TOL) {
                    if (++no_improve >= GD_PATIENCE) {
                        stopped_at = iter + 1;
                        std::cout << "    Early stop at iter " << stopped_at
                                  << "\n";
                        break;
                    }
                } else {
                    best_loss  = loss;
                    no_improve = 0;
                }
            }
        }

        Eigen::VectorXd hf  = sigmoid(X_int * theta_);
        auto            met = evaluate(y, hf, 0.5);
        std::cout << "    [stopped=" << stopped_at << "]"
                  << "  acc="  << met.accuracy
                  << "  prec=" << met.precision
                  << "  rec="  << met.recall
                  << "  F1="   << met.f1 << "\n";
    }
};

} // namespace TSP

#endif // AUTOLOGISTIC_MODEL_H
