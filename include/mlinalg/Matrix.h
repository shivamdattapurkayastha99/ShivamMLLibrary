#pragma once
#include <vector>
#include <stdexcept>
#include <sstream>

namespace mlinalg {

    class Matrix {
    public:
        size_t rows, cols;
        std::vector<double> data; // row-major

        Matrix();
        Matrix(size_t r, size_t c, double init = 0.0);
        static Matrix identity(size_t n);

        double& operator()(size_t r, size_t c);
        double operator()(size_t r, size_t c) const;

        Matrix transpose() const;
        Matrix operator*(const Matrix& other) const;
        std::vector<double> operator*(const std::vector<double>& vec) const;
        Matrix operator+(const Matrix& other) const;
        Matrix operator-(const Matrix& other) const;
        Matrix operator*(double scalar) const;

        // solve Ax = b (square A), returns x; throws on singular or mismatch
        static std::vector<double> solve_linear_system(Matrix A, std::vector<double> b);

        // helpful: convert vector to single-column Matrix and back
        static Matrix from_vector(const std::vector<double>& v);
        std::vector<double> to_vector() const;

        std::string str() const;
    };

} // namespace mlinalg
