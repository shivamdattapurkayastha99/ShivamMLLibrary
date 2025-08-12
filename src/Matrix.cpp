#include "mlinalg/Matrix.h"
#include <cmath>
#include <algorithm>
#include <iomanip>

namespace mlinalg {

    Matrix::Matrix() : rows(0), cols(0), data() {}
    Matrix::Matrix(size_t r, size_t c, double init) : rows(r), cols(c), data(r* c, init) {}

    Matrix Matrix::identity(size_t n) {
        Matrix I(n, n, 0.0);
        for (size_t i = 0; i < n; ++i) I(i, i) = 1.0;
        return I;
    }

    double& Matrix::operator()(size_t r, size_t c) {
        if (r >= rows || c >= cols) throw std::out_of_range("Matrix index out of range");
        return data[r * cols + c];
    }
    double Matrix::operator()(size_t r, size_t c) const {
        if (r >= rows || c >= cols) throw std::out_of_range("Matrix index out of range");
        return data[r * cols + c];
    }

    Matrix Matrix::transpose() const {
        Matrix T(cols, rows);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                T(j, i) = (*this)(i, j);
        return T;
    }

    Matrix Matrix::operator*(const Matrix& other) const {
        if (cols != other.rows) throw std::invalid_argument("Matrix multiply: dimension mismatch");
        Matrix R(rows, other.cols, 0.0);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t k = 0; k < cols; ++k) {
                double aik = (*this)(i, k);
                for (size_t j = 0; j < other.cols; ++j) {
                    R(i, j) += aik * other(k, j);
                }
            }
        }
        return R;
    }

    std::vector<double> Matrix::operator*(const std::vector<double>& vec) const {
        if (cols != vec.size()) throw std::invalid_argument("Matrix*vector: dimension mismatch");
        std::vector<double> out(rows, 0.0);
        for (size_t i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (size_t j = 0; j < cols; ++j) sum += (*this)(i, j) * vec[j];
            out[i] = sum;
        }
        return out;
    }

    Matrix Matrix::operator+(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) throw std::invalid_argument("Matrix add: dimension mismatch");
        Matrix R(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) R.data[i] = data[i] + other.data[i];
        return R;
    }

    Matrix Matrix::operator-(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) throw std::invalid_argument("Matrix sub: dimension mismatch");
        Matrix R(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) R.data[i] = data[i] - other.data[i];
        return R;
    }

    Matrix Matrix::operator*(double scalar) const {
        Matrix R(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) R.data[i] = data[i] * scalar;
        return R;
    }

    Matrix Matrix::from_vector(const std::vector<double>& v) {
        Matrix m(v.size(), 1);
        for (size_t i = 0; i < v.size(); ++i) m(i, 0) = v[i];
        return m;
    }

    std::vector<double> Matrix::to_vector() const {
        if (cols != 1) throw std::invalid_argument("to_vector expects single column matrix");
        return data;
    }

    std::string Matrix::str() const {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < rows; ++i) {
            if (i) oss << " ";
            oss << "[";
            for (size_t j = 0; j < cols; ++j) {
                oss << std::fixed << std::setprecision(4) << (*this)(i, j);
                if (j + 1 < cols) oss << ", ";
            }
            oss << "]";
            if (i + 1 < rows) oss << "\n";
        }
        oss << "]";
        return oss.str();
    }

    // Solve linear system A x = b using Gaussian elimination with partial pivoting.
    // A is copied because we perform row operations.
    std::vector<double> Matrix::solve_linear_system(Matrix A, std::vector<double> b) {
        size_t n = A.rows;
        if (A.cols != n) throw std::invalid_argument("Matrix must be square to solve");
        if (b.size() != n) throw std::invalid_argument("Right-hand side size mismatch");

        // Forward elimination
        for (size_t k = 0; k < n; ++k) {
            // Partial pivoting
            size_t piv = k;
            double maxv = std::abs(A(k, k));
            for (size_t i = k + 1; i < n; ++i) {
                double val = std::abs(A(i, k));
                if (val > maxv) { maxv = val; piv = i; }
            }
            if (maxv < 1e-12) throw std::runtime_error("Matrix is singular or nearly singular");

            if (piv != k) {
                // swap rows k and piv in A and b
                for (size_t j = 0; j < n; ++j) std::swap(A(k, j), A(piv, j));
                std::swap(b[k], b[piv]);
            }

            // eliminate
            double akk = A(k, k);
            for (size_t i = k + 1; i < n; ++i) {
                double factor = A(i, k) / akk;
                b[i] -= factor * b[k];
                for (size_t j = k; j < n; ++j) {
                    A(i, j) -= factor * A(k, j);
                }
            }
        }

        // Back substitution
        std::vector<double> x(n, 0.0);
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = b[i];
            for (size_t j = i + 1; j < n; ++j) s -= A(i, j) * x[j];
            double aii = A(i, i);
            if (std::abs(aii) < 1e-12) throw std::runtime_error("Division by zero in back substitution");
            x[i] = s / aii;
        }
        return x;
    }

} 
