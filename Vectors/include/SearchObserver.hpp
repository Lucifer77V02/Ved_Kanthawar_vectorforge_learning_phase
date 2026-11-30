#pragma once

#include <string>
#include <utility>
#include <vector>

class ISearchObserver {
public:
    virtual ~ISearchObserver() = default;
    virtual void onVisit(const std::string& id, double distance) = 0;
};

class RecordingSearchObserver : public ISearchObserver {
public:
    void onVisit(const std::string& id, double distance) override {
        visited_.emplace_back(id, distance);
    }

    const std::vector<std::pair<std::string, double>>& visited() const {
        return visited_;
    }

    void clear() { visited_.clear(); }

private:
    std::vector<std::pair<std::string, double>> visited_;
};