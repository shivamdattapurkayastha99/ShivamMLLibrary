#pragma once
#include "../include/mlinalg/Matrix.h"
#include <vector>

namespace ml {

    class LinearRegression {
    public:
        // weight vector including intercept as last element if fit_intercept==true
        std::vector<double> weights;
        bool fit_intercept;

        LinearRegression(bool fit_intercept = true);

        // Fit using normal equation: optionally do L2 (ridge) regularization lambda>=0
        void fit_normal_equation(const std::vector<std::vector<double>>& X,
            const std::vector<double>& y,
            double lambda = 0.0);

        // Fit using batch gradient descent: lambda is L2 regularization coefficient
        void fit_gradient_descent(const std::vector<std::vector<double>>& X,
            const std::vector<double>& y,
            double lr = 0.01,
            int epochs = 1000,
            double lambda = 0.0);

        // Predict
        std::vector<double> predict(const std::vector<std::vector<double>>& X) const;

        // Mean squared error
        static double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred);
    };

} // namespace ml
