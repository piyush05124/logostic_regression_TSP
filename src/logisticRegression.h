#ifndef LOGISTIC_REGRESSION_H
#define LOGISTIC_REGRESSION_H

#include <Eigen/Dense>
#include <vector>
#include <stdexcept>

class LogisticRegression {
private:
    Eigen::VectorXd theta;
    int             num_features;
    bool            is_fitted;

    Eigen::VectorXd sigmoid(const Eigen::VectorXd& z) const;
    double cost_function(const Eigen::VectorXd& h,
                         const Eigen::VectorXd& y,
                         double positive_weight,
                         double lambda) const;
    Eigen::MatrixXd add_intercept(const Eigen::MatrixXd& X) const;

    struct Metrics { double accuracy, precision, recall, f1; };
    Metrics evaluate(const Eigen::VectorXd& y_true,
                     const Eigen::VectorXd& probs,
                     double threshold) const;

public:
    explicit LogisticRegression(int n_features);

    /**
     * Gradient descent with early stopping.
     * Checks loss every CHECK_EVERY=500 iterations.
     * Stops when improvement < tol for `patience` consecutive checks.
     */
    void fit(const Eigen::MatrixXd& X_raw,
             const Eigen::VectorXd& y,
             int    num_iterations,
             double learning_rate,
             double positive_weight = 1.0,
             double lambda          = 0.01,
             double tol             = 1e-5,
             int    patience        = 10,
             bool   verbose         = false);

    /** Predicted probabilities P(y=1|x). */
    Eigen::VectorXd predict_proba(const Eigen::MatrixXd& X_raw) const;

    /** Hard binary predictions at given threshold. */
    Eigen::VectorXd predict(const Eigen::MatrixXd& X_raw,
                            double threshold = 0.80) const;

    /**
     * k-Fold cross-validation.
     * Each fold trains with early stopping (tol, patience).
     * Returns mean F1 across all folds.
     */
    double cross_validate(const Eigen::MatrixXd& X_raw,
                          const Eigen::VectorXd& y,
                          int    k,
                          int    num_iterations,
                          double learning_rate,
                          double positive_weight = 1.0,
                          double lambda          = 0.01,
                          double tol             = 1e-5,
                          int    patience        = 10);

    const Eigen::VectorXd& get_theta() const { return theta; }

    void set_theta(const Eigen::VectorXd& t) {
        theta     = t;
        is_fitted = true;
    }

    bool fitted() const { return is_fitted; }
};

#endif // LOGISTIC_REGRESSION_H
