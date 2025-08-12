#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include "mlinalg/CSV.h"
#include "ml/LinearRegression.h"

int main() {
    using namespace mlinalg;
    using namespace ml;

    std::string path = "D:\\ML library in cpp\\MLLibrary\\test\\data.csv"; 
    bool has_header = false;
    std::vector<std::vector<double>> rows;
    try {
        rows = load_csv(path, has_header);
    }
    catch (const std::exception& e) {
        std::cerr << "Error loading CSV: " << e.what() << "\n";
        std::cerr << "Create a small data.csv for testing, e.g.:\n";
        std::cerr << "1.0,2.0,3.0\n2.0,3.0,4.5\n3.0,1.0,3.2\n";
        return 1;
    }

    if (rows.empty()) { std::cerr << "CSV empty\n"; return 1; }

    // Split features and target
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (auto& r : rows) {
        if (r.size() < 2) continue;
        std::vector<double> xi(r.begin(), r.end() - 1);
        double yi = r.back();
        X.push_back(xi);
        y.push_back(yi);
    }

    // Simple shuffle + train/test split
    std::vector<size_t> idx(X.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::mt19937 rng(12345);
    std::shuffle(idx.begin(), idx.end(), rng);

    size_t ntrain = (size_t)(0.8 * idx.size());
    std::vector<std::vector<double>> Xtrain, Xtest;
    std::vector<double> ytrain, ytest;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (i < ntrain) {
            Xtrain.push_back(X[idx[i]]);
            ytrain.push_back(y[idx[i]]);
        }
        else {
            Xtest.push_back(X[idx[i]]);
            ytest.push_back(y[idx[i]]);
        }
    }

    LinearRegression lr(true);

    // Fit normal equation (ridge lambda = 1e-3)
    lr.fit_normal_equation(Xtrain, ytrain, 1e-3);
    auto pred_train = lr.predict(Xtrain);
    auto pred_test = lr.predict(Xtest);
    std::cout << "Weights (normal eq):\n";
    for (size_t i = 0; i < lr.weights.size(); ++i) std::cout << lr.weights[i] << (i + 1 < lr.weights.size() ? ", " : "\n");
    std::cout << "Train MSE: " << LinearRegression::mse(ytrain, pred_train) << "\n";
    std::cout << "Test MSE:  " << LinearRegression::mse(ytest, pred_test) << "\n\n";

    // Fit gradient descent
    LinearRegression lr2(true);
    lr2.fit_gradient_descent(Xtrain, ytrain, 0.01, 2000, 1e-3);
    auto pred_test2 = lr2.predict(Xtest);
    std::cout << "Weights (grad desc):\n";
    for (size_t i = 0; i < lr2.weights.size(); ++i) std::cout << lr2.weights[i] << (i + 1 < lr2.weights.size() ? ", " : "\n");
    std::cout << "Test MSE (gd): " << LinearRegression::mse(ytest, pred_test2) << "\n";

    return 0;
}
