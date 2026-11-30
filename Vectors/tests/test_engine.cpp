#include "VectorEngine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static bool approxEqual(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) < eps;
}

void testDistanceMetrics() {
    auto l2 = DistanceMetricFactory::create("l2");
    auto cosine = DistanceMetricFactory::create("cosine");
    auto dot = DistanceMetricFactory::create("dot");

    std::vector<double> a = {1.0, 2.0, 3.0};
    std::vector<double> b = {4.0, 6.0, 3.0};

    // L2: sqrt((4-1)^2 + (6-2)^2 + (3-3)^2) = sqrt(9 + 16 + 0) = 5.0
    assert(approxEqual(l2->compute(a, b), 5.0));

    // Cosine: dot = 1*4 + 2*6 + 3*3 = 25; ||a|| = sqrt(14); ||b|| = sqrt(61)
    double expectedCosine = 1.0 - (25.0 / (std::sqrt(14.0) * std::sqrt(61.0)));
    assert(approxEqual(cosine->compute(a, b), expectedCosine));

    // Dot (negated): -(4 + 12 + 9) = -25.0
    assert(approxEqual(dot->compute(a, b), -25.0));

    // Zero vector in cosine should throw
    bool threw = false;
    try {
        cosine->compute({0.0, 0.0, 0.0}, a);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    std::cout << "[PASS] testDistanceMetrics\n";
}

void testTopKSearch() {
    const std::string walFile = "test_topk.wal";
    std::remove(walFile.c_str());

    VectorEngine engine(
        2,
        std::make_unique<FlatVectorIndex>(),
        DistanceMetricFactory::create("l2"),
        std::make_unique<WriteAheadLog>(walFile)
    );

    // Insert 25 vectors at (i, 0) for i = 1..25
    for (int i = 1; i <= 25; ++i) {
        engine.insert("v" + std::to_string(i), {static_cast<double>(i), 0.0});
    }

    // Query near (0, 0): closest should be v1, v2, v3, v4, v5
    auto top3 = engine.search({0.0, 0.0}, 3);
    assert(top3.size() == 3);
    assert(top3[0].id == "v1" && top3[1].id == "v2" && top3[2].id == "v3");

    auto top5 = engine.search({0.0, 0.0}, 5);
    assert(top5.size() == 5);
    assert(top5[3].id == "v4" && top5[4].id == "v5");

    // Bonus: test SearchObserver
    RecordingSearchObserver observer;
    engine.search({0.0, 0.0}, 3, &observer);
    assert(observer.visited().size() == 25);

    std::remove(walFile.c_str());
    std::cout << "[PASS] testTopKSearch (including observer)\n";
}

void testUpdateAndDelete() {
    const std::string walFile = "test_upd_del.wal";
    std::remove(walFile.c_str());

    VectorEngine engine(
        2,
        std::make_unique<FlatVectorIndex>(),
        DistanceMetricFactory::create("l2"),
        std::make_unique<WriteAheadLog>(walFile)
    );

    engine.insert("a", {1.0, 0.0});
    engine.insert("b", {10.0, 0.0});

    // Update "b" to be closer than "a"
    engine.insert("b", {0.5, 0.0});
    auto res = engine.search({0.0, 0.0}, 2);
    assert(res[0].id == "b" && res[1].id == "a");

    // Delete "b"
    assert(engine.remove("b") == true);
    res = engine.search({0.0, 0.0}, 2);
    assert(res.size() == 1 && res[0].id == "a");

    std::remove(walFile.c_str());
    std::cout << "[PASS] testUpdateAndDelete\n";
}

void testEdgeCases() {
    const std::string walFile = "test_edges.wal";
    std::remove(walFile.c_str());

    VectorEngine engine(
        3,
        std::make_unique<FlatVectorIndex>(),
        DistanceMetricFactory::create("l2"),
        std::make_unique<WriteAheadLog>(walFile)
    );

    // Search empty engine
    assert(engine.search({1.0, 2.0, 3.0}, 5).empty());

    // Delete non-existent ID
    assert(engine.remove("ghost") == false);

    engine.insert("v1", {1.0, 1.0, 1.0});

    // k = 0
    assert(engine.search({1.0, 1.0, 1.0}, 0).empty());

    // k > stored vectors
    auto res = engine.search({1.0, 1.0, 1.0}, 10);
    assert(res.size() == 1);

    // Mismatched dimension on insert
    bool threwInsert = false;
    try {
        engine.insert("bad", {1.0, 2.0});
    } catch (const std::invalid_argument&) {
        threwInsert = true;
    }
    assert(threwInsert);

    // Mismatched dimension on search
    bool threwSearch = false;
    try {
        engine.search({1.0}, 1);
    } catch (const std::invalid_argument&) {
        threwSearch = true;
    }
    assert(threwSearch);

    std::remove(walFile.c_str());
    std::cout << "[PASS] testEdgeCases\n";
}

void testCrashRecovery() {
    const std::string walFile = "test_recovery.wal";
    std::remove(walFile.c_str());

    std::vector<SearchResult> beforeCrash;

    {
        VectorEngine engine(
            2,
            std::make_unique<FlatVectorIndex>(),
            DistanceMetricFactory::create("l2"),
            std::make_unique<WriteAheadLog>(walFile)
        );

        engine.insert("v1", {1.0, 1.0});
        engine.insert("v2", {2.0, 2.0});
        engine.insert("v3", {3.0, 3.0});
        engine.insert("v4", {4.0, 4.0});
        engine.insert("v5", {5.0, 5.0});

        engine.remove("v2");
        engine.remove("v4");

        beforeCrash = engine.search({0.0, 0.0}, 5);
        assert(beforeCrash.size() == 3);
    } // engine destroyed here

    {
        VectorEngine recoveredEngine(
            2,
            std::make_unique<FlatVectorIndex>(),
            DistanceMetricFactory::create("l2"),
            std::make_unique<WriteAheadLog>(walFile)
        );

        recoveredEngine.recover();
        auto afterCrash = recoveredEngine.search({0.0, 0.0}, 5);

        assert(afterCrash.size() == beforeCrash.size());
        for (size_t i = 0; i < beforeCrash.size(); ++i) {
            assert(afterCrash[i].id == beforeCrash[i].id);
            assert(approxEqual(afterCrash[i].distance, beforeCrash[i].distance));
        }
    }

    std::remove(walFile.c_str());
    std::cout << "[PASS] testCrashRecovery\n";
}

int main() {
    testDistanceMetrics();
    testTopKSearch();
    testUpdateAndDelete();
    testEdgeCases();
    testCrashRecovery();
    std::cout << "All tests passed!\n";
    return 0;
}