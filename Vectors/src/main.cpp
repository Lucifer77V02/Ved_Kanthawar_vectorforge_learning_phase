#include "VectorEngine.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    size_t dimension = 3;
    std::string metricName = "l2";
    std::string logPath = "vectorforge.wal";

    if (argc >= 2) dimension = std::stoul(argv[1]);
    if (argc >= 3) metricName = argv[2];
    if (argc >= 4) logPath = argv[3];

    try {
        VectorEngine engine(
            dimension,
            std::make_unique<FlatVectorIndex>(),
            DistanceMetricFactory::create(metricName),
            std::make_unique<WriteAheadLog>(logPath)
        );

        std::cout << "Mini-VectorForge started (dim=" << dimension
                  << ", metric=" << metricName
                  << ", log=" << logPath << ")\n";
        std::cout << "Commands: INSERT <id> <v1..vn> | DELETE <id> | SEARCH <k> <q1..qn> | RECOVER | QUIT\n";

        std::string line;
        while (std::cout << "> " && std::getline(std::cin, line)) {
            if (line.empty()) continue;

            std::istringstream iss(line);
            std::string cmd;
            iss >> cmd;

            try {
                if (cmd == "INSERT") {
                    std::string id;
                    if (!(iss >> id)) {
                        std::cerr << "Error: Missing ID.\n";
                        continue;
                    }
                    std::vector<double> vec;
                    double val;
                    while (iss >> val) {
                        vec.push_back(val);
                    }
                    engine.insert(id, vec);
                    std::cout << "OK (inserted " << id << ")\n";
                } else if (cmd == "DELETE") {
                    std::string id;
                    if (!(iss >> id)) {
                        std::cerr << "Error: Missing ID.\n";
                        continue;
                    }
                    bool existed = engine.remove(id);
                    std::cout << (existed ? "OK (deleted " : "OK (not found: ") << id << ")\n";
                } else if (cmd == "SEARCH") {
                    size_t k = 0;
                    if (!(iss >> k)) {
                        std::cerr << "Error: Missing k.\n";
                        continue;
                    }
                    std::vector<double> query;
                    double val;
                    while (iss >> val) {
                        query.push_back(val);
                    }
                    auto results = engine.search(query, k);
                    if (results.empty()) {
                        std::cout << "(no results)\n";
                    } else {
                        for (const auto& r : results) {
                            std::cout << r.id << " : " << r.distance << "\n";
                        }
                    }
                } else if (cmd == "RECOVER") {
                    engine.recover();
                    std::cout << "OK (recovered " << engine.size() << " vectors)\n";
                } else if (cmd == "QUIT") {
                    break;
                } else {
                    std::cerr << "Unknown command: " << cmd << "\n";
                }
            } catch (const std::exception& e) {
                std::cerr << "Error: " << e.what() << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}