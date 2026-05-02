#include "logisticRegression.h"
#include <iostream>
#include <numeric>
#include <algorithm>
#include <random>
#include <cmath>
#include <stdexcept>
#include <limits>

using namespace Eigen;

LogisticRegression::LogisticRegression(int n_features)
    : num_features(n_features), is_fitted(false)
{
    theta = VectorXd::Zero(n_features + 1);
}

VectorXd LogisticRegression::sigmoid(const VectorXd& z) const {
    return 1.0 / (1.0 + (-z.array()).exp());
}

MatrixXd LogisticRegression::add_intercept(const MatrixXd& X) const {
    MatrixXd out(X.rows(), X.cols() + 1);
    out << MatrixXd::Ones(X.rows(), 1), X;
    return out;
}

double LogisticRegression::cost_function(const VectorXd& h,
                                          const VectorXd& y,
                                          double positive_weight,
                                          double lambda) const {
    const double eps = 1e-15;
    ArrayXd hc   = h.array().min(1.0 - eps).max(eps);
    ArrayXd term = -positive_weight * y.array() * hc.log()
                   - (1.0 - y.array()) * (1.0 - hc).log();
    double data_loss = term.mean();
    double reg_loss  = 0.0;
    if (lambda > 0.0 && theta.size() > 1)
        reg_loss = lambda * theta.tail(theta.size()-1).squaredNorm()
                   / (2.0 * y.size());
    return data_loss + reg_loss;
}

LogisticRegression::Metrics
LogisticRegression::evaluate(const VectorXd& y_true,
                              const VectorXd& probs,
                              double threshold) const {
    int TP=0, FP=0, TN=0, FN=0;
    for (int i = 0; i < (int)y_true.size(); ++i) {
        bool pred   = probs(i) >= threshold;
        bool actual = y_true(i) > 0.5;
        if      ( pred &&  actual) ++TP;
        else if ( pred && !actual) ++FP;
        else if (!pred &&  actual) ++FN;
        else                       ++TN;
    }
    double acc  = (double)(TP+TN) / y_true.size();
    double prec = (TP+FP) > 0 ? (double)TP/(TP+FP) : 0.0;
    double rec  = (TP+FN) > 0 ? (double)TP/(TP+FN) : 0.0;
    double f1   = (prec+rec) > 0 ? 2.0*prec*rec/(prec+rec) : 0.0;
    return {acc, prec, rec, f1};
}

// -----------------------------------------------------------------------
// fit() with early stopping
// Checks loss every CHECK_EVERY iterations.
// Stops if improvement < tol for `patience` consecutive checks.
// -----------------------------------------------------------------------
void LogisticRegression::fit(const MatrixXd& X_raw,
                              const VectorXd& y,
                              int    num_iterations,
                              double learning_rate,
                              double positive_weight,
                              double lambda,
                              double tol,
                              int    patience,
                              bool   verbose)
{
    theta     = VectorXd::Zero(X_raw.cols() + 1);
    is_fitted = false;

    // LR1 FIX: guard against empty training set — division by m=0 is UB
    if (y.size() == 0) {
        std::cerr << "LogisticRegression::fit() called with empty training set — skipping.\n";
        return;
    }

    MatrixXd X = add_intercept(X_raw);
    const int m = (int)y.size();

    VectorXd w = VectorXd::Ones(m);
    for (int i = 0; i < m; ++i)
        if (y(i) > 0.5) w(i) = positive_weight;

    const int CHECK_EVERY = 500;
    double best_loss  = std::numeric_limits<double>::max();
    int    no_improve = 0;
    int    stopped_at = num_iterations;

    for (int iter = 0; iter < num_iterations; ++iter) {
        VectorXd h        = sigmoid(X * theta);
        VectorXd residual = h - y;

        VectorXd grad = (X.transpose() * (w.array() * residual.array()).matrix()) / m;

        if (lambda > 0.0 && theta.size() > 1) {
            VectorXd reg = VectorXd::Zero(theta.size());
            reg.tail(theta.size()-1) = lambda * theta.tail(theta.size()-1) / m;
            grad += reg;
        }

        theta -= learning_rate * grad;

        // Early stopping check
        if ((iter + 1) % CHECK_EVERY == 0) {
            VectorXd h2  = sigmoid(X * theta);
            double   loss = cost_function(h2, y, positive_weight, lambda);

            if (verbose) {
                auto met = evaluate(y, h2, 0.5);
                std::cout << "  iter=" << (iter+1)
                          << "  loss=" << loss
                          << "  acc="  << met.accuracy
                          << "  prec=" << met.precision
                          << "  rec="  << met.recall
                          << "  F1="   << met.f1 << "\n";
            }

            if ((best_loss - loss) < tol) {
                if (++no_improve >= patience) {
                    stopped_at = iter + 1;
                    std::cout << "  Early stop at iter " << stopped_at
                              << " (no improvement for " << patience
                              << " x " << CHECK_EVERY << " iters)\n";
                    break;
                }
            } else {
                best_loss  = loss;
                no_improve = 0;
            }
        }
    }

    is_fitted = true;

    // Always print final training metrics
    VectorXd h  = sigmoid(X * theta);
    auto     met = evaluate(y, h, 0.5);
    std::cout << "  [stopped at " << stopped_at << "]"
              << "  acc="  << met.accuracy
              << "  prec=" << met.precision
              << "  rec="  << met.recall
              << "  F1="   << met.f1 << "\n";
}

VectorXd LogisticRegression::predict_proba(const MatrixXd& X_raw) const {
    if (!is_fitted)
        throw std::runtime_error(
            "LogisticRegression: call fit() or set_theta() before predict_proba().");
    return sigmoid(add_intercept(X_raw) * theta);
}

VectorXd LogisticRegression::predict(const MatrixXd& X_raw, double threshold) const {
    VectorXd probs = predict_proba(X_raw);
    VectorXd out   = VectorXd::Zero(probs.size());
    for (int i = 0; i < (int)probs.size(); ++i)
        out(i) = probs(i) >= threshold ? 1.0 : 0.0;
    return out;
}

// -----------------------------------------------------------------------
// cross_validate() — each fold trains with early stopping
// -----------------------------------------------------------------------
double LogisticRegression::cross_validate(const MatrixXd& X_raw,
                                           const VectorXd& y,
                                           int    k,
                                           int    num_iterations,
                                           double learning_rate,
                                           double positive_weight,
                                           double lambda,
                                           double tol,
                                           int    patience)
{
    int m         = X_raw.rows();
    int fold_size = m / k;

    std::vector<int> idx(m);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(idx.begin(), idx.end(), rng);

    double sum_acc=0, sum_prec=0, sum_rec=0, sum_f1=0;
    std::cout << "\n--- " << k << "-Fold Cross-Validation (early stopping per fold) ---\n";

    for (int fold = 0; fold < k; ++fold) {
        int t_start = fold * fold_size;
        int t_end   = (fold == k-1) ? m : t_start + fold_size;
        int t_size  = t_end - t_start;
        int tr_size = m - t_size;

        MatrixXd X_tr(tr_size, X_raw.cols()), X_te(t_size, X_raw.cols());
        VectorXd y_tr(tr_size), y_te(t_size);
        int tri=0, tei=0;
        for (int j = 0; j < m; ++j) {
            if (j >= t_start && j < t_end) {
                X_te.row(tei) = X_raw.row(idx[j]);
                y_te(tei++)   = y(idx[j]);
            } else {
                X_tr.row(tri) = X_raw.row(idx[j]);
                y_tr(tri++)   = y(idx[j]);
            }
        }

        std::cout << "Fold " << fold+1 << "/" << k << ":\n";
        // Each fold uses early stopping — no wasted iterations
        fit(X_tr, y_tr, num_iterations, learning_rate,
            positive_weight, lambda, tol, patience, /*verbose=*/false);

        VectorXd probs = predict_proba(X_te);
        auto     met   = evaluate(y_te, probs, 0.5);
        sum_acc  += met.accuracy;
        sum_prec += met.precision;
        sum_rec  += met.recall;
        sum_f1   += met.f1;

        std::cout << "  Val  acc="  << met.accuracy
                  << "  prec=" << met.precision
                  << "  rec="  << met.recall
                  << "  F1="   << met.f1 << "\n";
    }

    std::cout << "\n--- CV Summary ---\n"
              << "  Mean acc="  << sum_acc/k
              << "  prec=" << sum_prec/k
              << "  rec="  << sum_rec/k
              << "  F1="   << sum_f1/k  << "\n";

    return sum_f1 / k;
}
