#include "mlinalg/CSV.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>

namespace mlinalg {

    static std::string trim(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && isspace((unsigned char)s[a])) ++a;
        size_t b = s.size();
        while (b > a && isspace((unsigned char)s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    std::vector<std::vector<double>> load_csv(const std::string& path, bool has_header) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Could not open CSV file: " + path);
        std::vector<std::vector<double>> out;
        std::string line;
        if (has_header) std::getline(ifs, line); // skip header

        while (std::getline(ifs, line)) {
            line = trim(line);
            if (line.empty()) continue;
            std::vector<double> row;
            std::istringstream ss(line);
            std::string token;
            while (std::getline(ss, token, ',')) {
                token = trim(token);
                if (token.empty()) row.push_back(0.0);
                else {
                    try {
                        double v = std::stod(token);
                        row.push_back(v);
                    }
                    catch (...) {
                        
                        row.push_back(0.0);
                    }
                }
            }
            out.push_back(row);
        }
        return out;
    }

} 
