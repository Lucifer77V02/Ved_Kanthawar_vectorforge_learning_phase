#pragma once

#include "DistanceMetric.hpp"
#include "SearchObserver.hpp"
#include "VectorIndex.hpp"
#include "WriteAheadLog.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class VectorEngine {
public:
    VectorEngine(size_t dimension,
                 std::unique_ptr<IVectorIndex> index,
                 std::unique_ptr<IDistanceMetric> metric,
                 std::unique_ptr<WriteAheadLog> wal)
        : dimension_(dimension),
          index_(std::move(index)),
          metric_(std::move(metric)),
          wal_(std::move(wal)) {
        if (dimension_ == 0) {
            throw std::invalid_argument("Engine dimension must be greater than 0.");
        }
        if (!index_ || !metric_ || !wal_) {
            throw std::invalid_argument("Engine components must not be null.");
        }
    }

    void insert(const std::string& id, const std::vector<double>& vec) {
        if (id.empty()) {
            throw std::invalid_argument("Vector ID must not be empty.");
        }
        validateDimension(vec);

        // Write-Ahead: persist to disk BEFORE updating memory
        wal_->logInsert(id, vec);
        index_->upsert(id, vec);
    }

    bool remove(const std::string& id) {
        if (id.empty()) {
            throw std::invalid_argument("Vector ID must not be empty.");
        }

        // Write-Ahead: persist delete BEFORE updating memory
        wal_->logDelete(id);
        return index_->erase(id);
    }

    std::vector<SearchResult> search(const std::vector<double>& query,
                                     size_t k,
                                     ISearchObserver* observer = nullptr) const {
        validateDimension(query);
        return index_->search(query, k, *metric_, observer);
    }

    void recover() {
        index_->clear();
        auto entries = wal_->readAll();
        for (const auto& entry : entries) {
            if (entry.op == LogOp::INSERT) {
                if (entry.values.size() == dimension_) {
                    index_->upsert(entry.id, entry.values);
                }
            } else if (entry.op == LogOp::DELETE) {
                index_->erase(entry.id);
            }
        }
    }

    void setMetric(std::unique_ptr<IDistanceMetric> metric) {
        if (!metric) {
            throw std::invalid_argument("Metric must not be null.");
        }
        metric_ = std::move(metric);
    }

    size_t dimension() const { return dimension_; }
    size_t size() const { return index_->size(); }

private:
    void validateDimension(const std::vector<double>& vec) const {
        if (vec.empty() || vec.size() != dimension_) {
            throw std::invalid_argument(
                "Vector dimension mismatch. Expected " + std::to_string(dimension_) +
                ", got " + std::to_string(vec.size()) + ".");
        }
    }

    size_t dimension_;
    std::unique_ptr<IVectorIndex> index_;
    std::unique_ptr<IDistanceMetric> metric_;
    std::unique_ptr<WriteAheadLog> wal_;
};