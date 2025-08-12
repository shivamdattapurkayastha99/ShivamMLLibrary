#include "ml/LinearRegression.h"
#include "mlinalg/Matrix.h"
#include <numeric>
#include <iostream>
#include <cmath>

using namespace mlinalg;

namespace ml {

    LinearRegression::LinearRegression(bool fit_intercept_) : fit_intercept(fit_intercept_) {}

    static Matrix design_matrix_from_X(const std::vector<std::vector<double>>& X, bool add_intercept) {
        size_t n = X.size();
        if (n == 0) return Matrix(0, 0);
        size_t d = X[0].size();
        size_t cols = d + (add_intercept ? 1 : 0);
        Matrix M(n, cols);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < d; ++j) M(i, j) = X[i][j];
            if (add_intercept) M(i, d) = 1.0;
        }
        return M;
    }

    void LinearRegression::fit_normal_equation(const std::vector<std::vector<double>>& X,
        const std::vector<double>& y,
        double lambda) {
        Matrix A = design_matrix_from_X(X, fit_intercept);
        size_t n = A.rows;
        size_t p = A.cols;
        if (n == 0 || y.size() != n) throw std::invalid_argument("fit_normal_equation: dimension mismatch");

        Matrix At = A.transpose();
        Matrix AtA = At * A;

        // Adding regularization lambda * I 
        if (lambda > 0.0) {
            for (size_t i = 0; i < p; ++i) {
                
                if (fit_intercept && i == p - 1) continue;
                AtA(i, i) += lambda;
            }
        }

        
        std::vector<double> aty = At * y;

        
        std::vector<double> w = Matrix::solve_linear_system(AtA, aty);
        weights = w;
    }

    void LinearRegression::fit_gradient_descent(const std::vector<std::vector<double>>& X,
        const std::vector<double>& y,
        double lr,
        int epochs,
        double lambda) {
        Matrix A = design_matrix_from_X(X, fit_intercept);
        size_t n = A.rows;
        size_t p = A.cols;
        if (n == 0 || y.size() != n) throw std::invalid_argument("fit_gradient_descent: dimension mismatch");

        weights.assign(p, 0.0); 
        std::vector<double> grad(p, 0.0);

        for (int epoch = 0; epoch < epochs; ++epoch) {
            // compute predictions
            std::vector<double> preds = A * weights;

            // compute residuals
            for (size_t j = 0; j < p; ++j) grad[j] = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double e = preds[i] - y[i];
                for (size_t j = 0; j < p; ++j) {
                    grad[j] += e * A(i, j);
                }
            }
            // average gradient and add regularization (exclude intercept)
            for (size_t j = 0; j < p; ++j) {
                grad[j] = (2.0 / (double)n) * grad[j];
                if (lambda > 0.0) {
                    if (fit_intercept && j == p - 1) {
                        
                    }
                    else {
                        grad[j] += 2.0 * lambda * weights[j];
                    }
                }
            }
            
            for (size_t j = 0; j < p; ++j) weights[j] -= lr * grad[j];
        }
    }

    std::vector<double> LinearRegression::predict(const std::vector<std::vector<double>>& X) const {
        Matrix A = design_matrix_from_X(X, fit_intercept);
        if (A.rows == 0) return {};
        std::vector<double> out = A * weights;
        return out;
    }

    double LinearRegression::mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        if (y_true.size() != y_pred.size()) throw std::invalid_argument("mse: size mismatch");
        double s = 0.0;
        for (size_t i = 0; i < y_true.size(); ++i) {
            double d = y_true[i] - y_pred[i];
            s += d * d;
        }
        return s / (double)y_true.size();
    }

} 
