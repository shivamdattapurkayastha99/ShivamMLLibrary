#pragma once
#include <string>
#include <vector>

namespace mlinalg {
    // Simple CSV loader: returns rows of doubles
    // Assumes delimiter is comma, ignores empty lines.
    std::vector<std::vector<double>> load_csv(const std::string& path, bool has_header = false);
}
