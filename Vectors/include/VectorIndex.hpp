#pragma once

#include "DistanceMetric.hpp"
#include "SearchObserver.hpp"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

struct SearchResult {
    std::string id;
    double distance;
};

class IVectorIndex {
public:
    virtual ~IVectorIndex() = default;
    virtual void upsert(const std::string& id, const std::vector<double>& vec) = 0;
    virtual bool erase(const std::string& id) = 0;
    virtual void clear() = 0;
    virtual size_t size() const = 0;
    virtual std::vector<SearchResult> search(const std::vector<double>& query,
                                             size_t k,
                                             const IDistanceMetric& metric,
                                             ISearchObserver* observer = nullptr) const = 0;
};

class FlatVectorIndex : public IVectorIndex {
public:
    void upsert(const std::string& id, const std::vector<double>& vec) override {
        vectors_[id] = vec;
    }

    bool erase(const std::string& id) override {
        return vectors_.erase(id) > 0;
    }

    void clear() override {
        vectors_.clear();
    }

    size_t size() const override {
        return vectors_.size();
    }

    std::vector<SearchResult> search(const std::vector<double>& query,
                                     size_t k,
                                     const IDistanceMetric& metric,
                                     ISearchObserver* observer = nullptr) const override {
        if (k == 0 || vectors_.empty()) {
            return {};
        }

        std::vector<SearchResult> results;
        results.reserve(vectors_.size());

        for (const auto& entry : vectors_) {
            const std::string& id = entry.first;
            const std::vector<double>& vec = entry.second;

            double dist = metric.compute(query, vec);
            if (observer) {
                observer->onVisit(id, dist);
            }
            results.push_back({id, dist});
        }

        size_t limit = std::min(k, results.size());
        std::partial_sort(results.begin(), results.begin() + limit, results.end(),
                          [](const SearchResult& a, const SearchResult& b) {
                              if (a.distance != b.distance) {
                                  return a.distance < b.distance;
                              }
                              return a.id < b.id;
                          });

        results.resize(limit);
        return results;
    }

private:
    std::unordered_map<std::string, std::vector<double>> vectors_;
};