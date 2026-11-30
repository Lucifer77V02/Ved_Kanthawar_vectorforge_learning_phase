#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class IDistanceMetric {
public:
    virtual ~IDistanceMetric() = default;
    virtual double compute(const std::vector<double>& a, const std::vector<double>& b) const = 0;
    virtual std::string name() const = 0;

protected:
    static void validateInputs(const std::vector<double>& a, const std::vector<double>& b) {
        if (a.empty() || b.empty()) {
            throw std::invalid_argument("Vectors must not be empty.");
        }
        if (a.size() != b.size()) {
            throw std::invalid_argument("Vector dimensions do not match.");
        }
    }
};

class L2Distance : public IDistanceMetric {
public:
    double compute(const std::vector<double>& a, const std::vector<double>& b) const override {
        validateInputs(a, b);
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    std::string name() const override { return "l2"; }
};

class CosineDistance : public IDistanceMetric {
public:
    double compute(const std::vector<double>& a, const std::vector<double>& b) const override {
        validateInputs(a, b);
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        if (normA == 0.0 || normB == 0.0) {
            throw std::invalid_argument("Cosine distance is undefined for zero-length vectors.");
        }
        double similarity = dot / (std::sqrt(normA) * std::sqrt(normB));
        // Clamp to [-1, 1] to guard against floating-point drift
        similarity = std::max(-1.0, std::min(1.0, similarity));
        return 1.0 - similarity;
    }

    std::string name() const override { return "cosine"; }
};

class DotProductDistance : public IDistanceMetric {
public:
    // Negated dot product so smaller score always means a closer match
    double compute(const std::vector<double>& a, const std::vector<double>& b) const override {
        validateInputs(a, b);
        double dot = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
        }
        return -dot;
    }

    std::string name() const override { return "dot"; }
};

class DistanceMetricFactory {
public:
    static std::unique_ptr<IDistanceMetric> create(std::string metricName) {
        std::transform(metricName.begin(), metricName.end(), metricName.begin(),
                       [](unsigned char c) { return std::tolower(c); });

        if (metricName == "l2") {
            return std::make_unique<L2Distance>();
        } else if (metricName == "cosine") {
            return std::make_unique<CosineDistance>();
        } else if (metricName == "dot") {
            return std::make_unique<DotProductDistance>();
        }
        throw std::invalid_argument("Unknown distance metric: " + metricName);
    }
};