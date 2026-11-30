#pragma once

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

enum class LogOp { INSERT, DELETE };

struct LogEntry {
    uint64_t seq;
    LogOp op;
    std::string id;
    std::vector<double> values;
};

class WriteAheadLog {
public:
    explicit WriteAheadLog(const std::string& filepath)
        : filepath_(filepath), nextSeq_(1) {
        openForAppend();
    }

    WriteAheadLog(const WriteAheadLog&) = delete;
    WriteAheadLog& operator=(const WriteAheadLog&) = delete;

    ~WriteAheadLog() {
        if (outFile_.is_open()) {
            outFile_.flush();
            outFile_.close();
        }
    }

    void logInsert(const std::string& id, const std::vector<double>& values) {
        if (!outFile_.is_open()) {
            throw std::runtime_error("WAL file is not open.");
        }
        outFile_ << nextSeq_++ << " INSERT " << id;
        outFile_ << std::setprecision(17);
        for (double v : values) {
            outFile_ << ' ' << v;
        }
        outFile_ << '\n';
        outFile_.flush();
        if (!outFile_) {
            throw std::runtime_error("Failed to write INSERT to WAL.");
        }
    }

    void logDelete(const std::string& id) {
        if (!outFile_.is_open()) {
            throw std::runtime_error("WAL file is not open.");
        }
        outFile_ << nextSeq_++ << " DELETE " << id << '\n';
        outFile_.flush();
        if (!outFile_) {
            throw std::runtime_error("Failed to write DELETE to WAL.");
        }
    }

    std::vector<LogEntry> readAll() {
       
        if (outFile_.is_open()) {
            outFile_.flush();
        }

        std::ifstream inFile(filepath_);
        if (!inFile.is_open()) {
            return {};
        }

        std::vector<LogEntry> entries;
        std::string line;
        uint64_t maxSeq = 0;

        while (std::getline(inFile, line)) {
            if (line.empty()) continue;

            std::istringstream iss(line);
            LogEntry entry;
            std::string opStr;
            if (!(iss >> entry.seq >> opStr >> entry.id)) {
                continue;
            }

            if (opStr == "INSERT") {
                entry.op = LogOp::INSERT;
                double val;
                while (iss >> val) {
                    entry.values.push_back(val);
                }
            } else if (opStr == "DELETE") {
                entry.op = LogOp::DELETE;
            } else {
                continue;
            }

            if (entry.seq > maxSeq) {
                maxSeq = entry.seq;
            }
            entries.push_back(std::move(entry));
        }

        nextSeq_ = maxSeq + 1;
        return entries;
    }

private:
    void openForAppend() {
        outFile_.open(filepath_, std::ios::out | std::ios::app);
        if (!outFile_.is_open()) {
            throw std::runtime_error("Unable to open WAL file: " + filepath_);
        }
    }

    std::string filepath_;
    std::ofstream outFile_;
    uint64_t nextSeq_;
};