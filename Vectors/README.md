# Mini-VectorForge

**Mini-VectorForge** is a lightweight, in-memory vector search engine built from scratch in **C++17**. It demonstrates clean Object-Oriented Programming (OOP) principles—abstraction, polymorphism, composition over inheritance, and RAII—while implementing core database concepts such as pluggable similarity metrics, Top-$K$ nearest-neighbor search, write-ahead logging (WAL) for crash recovery, and an optional observer hook for search telemetry.

---

## Table of Contents

1. [Architecture & How It Works](#architecture--how-it-works)
2. [OOP Principles & Design Patterns](#oop-principles--design-patterns)
3. [Project Structure](#project-structure)
4. [Detailed File & Function Reference](#detailed-file--function-reference)
   - [`include/DistanceMetric.hpp`](#1-includedistancemetrichpp)
   - [`include/SearchObserver.hpp`](#2-includesearchobserverhpp)
   - [`include/VectorIndex.hpp`](#3-includevectorindexhpp)
   - [`include/WriteAheadLog.hpp`](#4-includewriteaheadloghpp)
   - [`include/VectorEngine.hpp`](#5-includevectorenginehpp)
   - [`src/main.cpp`](#6-srcmaincpp)
   - [`tests/test_engine.cpp`](#7-teststest_enginecpp)
5. [Build & Run Instructions](#build--run-instructions)
6. [CLI Usage & Example Session](#cli-usage--example-session)
7. [Automated Test Suite](#automated-test-suite)

---

## Architecture & How It Works

Mini-VectorForge decouples storage, distance calculation, persistence, and coordination into independent components orchestrated by `VectorEngine`.

```text
                        ┌────────────────────────┐
                        │     CLI (main.cpp)     │
                        └───────────┬────────────┘
                                    │ commands
                                    ▼
                        ┌────────────────────────┐
                        │      VectorEngine      │
                        │  (Main Coordinator)    │
                        └───┬────────┬───────┬───┘
                            │        │       │
          ┌─────────────────┘        │       └─────────────────┐
          ▼                          ▼                         ▼
┌───────────────────┐     ┌─────────────────────┐    ┌───────────────────┐
│   WriteAheadLog   │     │    IVectorIndex     │    │  IDistanceMetric  │
│ (Append-Only WAL) │     │  (FlatVectorIndex)  │───►│ (L2/Cosine/Dot)   │
└─────────┬─────────┘     └──────────┬──────────┘    └───────────────────┘
          │                          │ optional hook
          ▼                          ▼
   [Disk: *.wal]          ┌─────────────────────┐
                          │   ISearchObserver   │
                          │ (Telemetry/Logging) │
                          └─────────────────────┘
```

### Core Operational Flows

1. **Insert / Update (`INSERT`)**
   - `VectorEngine` validates that the ID is non-empty and the vector's length matches the engine's configured dimension.
   - **Write-Ahead Rule:** The operation is appended to the WAL file on disk with an auto-incrementing sequence number and immediately flushed *before* memory is modified.
   - The vector is then inserted into (or updated in) the in-memory `IVectorIndex`.

2. **Delete (`DELETE`)**
   - `VectorEngine` validates the ID, logs a `DELETE` entry to the WAL and flushes it, and removes the vector from the in-memory index.

3. **Top-$K$ Search (`SEARCH`)**
   - `VectorEngine` validates the query vector's dimension and delegates the search to `IVectorIndex`, passing the active `IDistanceMetric` and an optional `ISearchObserver`.
   - `FlatVectorIndex` scans all stored vectors, computes the distance to each using the metric's polymorphic `compute()` method (without knowing which formula is active), notifies the observer if attached, and uses `std::partial_sort` to return the $K$ closest matches ordered from smallest distance to largest.

4. **Crash Recovery (`RECOVER`)**
   - `VectorEngine` clears the in-memory index and asks `WriteAheadLog` to read every line from the `.wal` file sequentially.
   - Each `INSERT` and `DELETE` record is replayed in order, reconstructing the exact pre-crash memory state and updating the WAL's sequence counter so future writes continue seamlessly.

---

## OOP Principles & Design Patterns

| Principle / Pattern | Where It Is Applied | Purpose |
| :--- | :--- | :--- |
| **Abstraction & Polymorphism** | `IDistanceMetric`, `IVectorIndex`, `ISearchObserver` | Allows swapping distance formulas, index structures (e.g., Flat vs. HNSW), or observers without modifying `VectorEngine`. |
| **Composition over Inheritance** | `VectorEngine` owns `std::unique_ptr` instances of index, metric, and WAL | Keeps components loosely coupled and injected via the constructor (Dependency Injection). |
| **RAII & Non-Copyability** | `WriteAheadLog` | Opens the file in the constructor, flushes and closes it automatically in the destructor, and deletes copy operations to prevent corrupted file handles. |
| **Strategy Pattern** | `L2Distance`, `CosineDistance`, `DotProductDistance` | Encapsulates interchangeable distance algorithms behind a uniform interface where smaller scores always mean closer matches. |
| **Factory Pattern** | `DistanceMetricFactory::create()` | Instantiates the correct metric dynamically at runtime from a string (`"l2"`, `"cosine"`, `"dot"`). |
| **Observer Pattern** | `ISearchObserver` / `RecordingSearchObserver` | Tracks visited vector IDs and distances during search without cluttering core search logic. |

---

## Project Structure

```text
mini-vectorforge/
├── include/
│   ├── DistanceMetric.hpp   # Distance metric interface, L2/Cosine/Dot implementations, and factory
│   ├── SearchObserver.hpp   # Observer interface and recording implementation for search telemetry
│   ├── VectorIndex.hpp      # Index interface, SearchResult struct, and FlatVectorIndex
│   ├── WriteAheadLog.hpp    # RAII append-only disk log for durability and recovery
│   └── VectorEngine.hpp     # Top-level engine coordinating WAL, index, and metric
├── src/
│   └── main.cpp             # Interactive command-line interface (CLI)
├── tests/
│   └── test_engine.cpp      # Automated unit and integration tests
└── README.md                # Project documentation
```

---

## Detailed File & Function Reference

### 1. `include/DistanceMetric.hpp`
Defines the distance calculation abstraction, three concrete similarity metrics, and a runtime factory. All metrics follow a unified convention: **a smaller score always indicates a closer match**.

* **`class IDistanceMetric`** (Abstract Base Class)
  * `virtual ~IDistanceMetric() = default`: Virtual destructor ensuring safe polymorphic cleanup.
  * `virtual double compute(const std::vector<double>& a, const std::vector<double>& b) const = 0`: Pure virtual method that computes the distance score between two vectors.
  * `virtual std::string name() const = 0`: Pure virtual method returning the metric's identifier string.
  * `static void validateInputs(const std::vector<double>& a, const std::vector<double>& b)` *(protected)*: Shared helper that throws `std::invalid_argument` if either vector is empty or if `a.size() != b.size()`.

* **`class L2Distance : public IDistanceMetric`**
  * `compute(a, b)`: Validates inputs and computes Euclidean distance: $\sqrt{\sum_{i} (a_i - b_i)^2}$.
  * `name()`: Returns `"l2"`.

* **`class CosineDistance : public IDistanceMetric`**
  * `compute(a, b)`: Validates inputs, computes the dot product and magnitudes ($\Vert{}a\Vert{}, \Vert{}b\Vert{}$), and throws `std::invalid_argument` if either vector is a zero-length vector (preventing division by zero). Clamps cosine similarity to $[-1.0, 1.0]$ to guard against floating-point drift, then returns $1.0 - \text{similarity}$.
  * `name()`: Returns `"cosine"`.

* **`class DotProductDistance : public IDistanceMetric`**
  * `compute(a, b)`: Validates inputs and returns the negated dot product ($-\sum_{i} a_i b_i$) so that higher inner products map to smaller (better) scores.
  * `name()`: Returns `"dot"`.

* **`class DistanceMetricFactory`**
  * `static std::unique_ptr<IDistanceMetric> create(std::string metricName)`: Normalizes `metricName` to lowercase and returns a heap-allocated `L2Distance`, `CosineDistance`, or `DotProductDistance`. Throws `std::invalid_argument` for unrecognized names.

---

### 2. `include/SearchObserver.hpp`
Implements the bonus search-tracking feature via the Observer pattern so search steps can be inspected without polluting `VectorIndex` with logging or debugging code.

* **`class ISearchObserver`** (Abstract Base Class)
  * `virtual ~ISearchObserver() = default`: Virtual destructor.
  * `virtual void onVisit(const std::string& id, double distance) = 0`: Callback invoked each time a candidate vector is evaluated during a search.

* **`class RecordingSearchObserver : public ISearchObserver`**
  * `onVisit(id, distance)`: Appends `(id, distance)` to an internal `visited_` vector.
  * `visited() const`: Returns a const reference to all recorded `(id, distance)` pairs.
  * `clear()`: Empties the recorded history so the observer can be reused across queries.

---

### 3. `include/VectorIndex.hpp`
Defines the in-memory storage and nearest-neighbor search contract alongside a brute-force flat index implementation.

* **`struct SearchResult`**
  * Holds a matched vector's `std::string id` and its computed `double distance`.

* **`class IVectorIndex`** (Abstract Base Class)
  * `upsert(id, vec)`: Inserts a new vector or overwrites an existing one with the same ID.
  * `erase(id)`: Deletes a vector by ID; returns `true` if it existed, `false` otherwise.
  * `clear()`: Removes all stored vectors from memory.
  * `size() const`: Returns the number of currently stored vectors.
  * `search(query, k, metric, observer = nullptr) const`: Returns up to `k` closest `SearchResult` items using the provided `IDistanceMetric` and optional `ISearchObserver`.

* **`class FlatVectorIndex : public IVectorIndex`**
  * Backed by `std::unordered_map<std::string, std::vector<double>> vectors_` for $O(1)$ average-case insert, update, and delete.
  * `upsert(id, vec)`: Assigns `vectors_[id] = vec`.
  * `erase(id)`: Calls `vectors_.erase(id) > 0`.
  * `clear()`: Calls `vectors_.clear()`.
  * `size() const`: Returns `vectors_.size()`.
  * `search(query, k, metric, observer) const`:
    * Immediately returns an empty vector if `k == 0` or the index is empty.
    * Iterates over all stored vectors, computes `metric.compute(query, vec)`, and notifies `observer->onVisit(id, dist)` if `observer != nullptr`.
    * Uses `std::partial_sort` to sort only the top `min(k, results.size())` elements in ascending order of `distance` (with `id` as a deterministic tie-breaker) in $O(N \log K)$ time, then resizes the result vector to `limit`.

---

### 4. `include/WriteAheadLog.hpp`
Provides durable, append-only disk persistence using RAII. Every line in the WAL file follows one of two human-readable text formats:
* `<seq> INSERT <id> <v1> <v2> ... <vn>`
* `<seq> DELETE <id>`

* **`enum class LogOp`**: Distinguishes between `INSERT` and `DELETE` log records.
* **`struct LogEntry`**: In-memory representation of a parsed WAL line containing `uint64_t seq`, `LogOp op`, `std::string id`, and `std::vector<double> values`.
* **`class WriteAheadLog`**
  * `explicit WriteAheadLog(const std::string& filepath)`: Initializes `filepath_` and `nextSeq_ = 1`, then calls `openForAppend()`.
  * `WriteAheadLog(const WriteAheadLog&) = delete` & `operator=(const WriteAheadLog&) = delete`: Explicitly prevents copying to avoid dual ownership of the underlying `std::ofstream`.
  * `~WriteAheadLog()`: Flushes and closes `outFile_` if it is open (RAII).
  * `logInsert(id, values)`: Writes the next sequence number, `"INSERT"`, the vector ID, and full-precision doubles (`std::setprecision(17)`) to disk, then calls `flush()`. Throws `std::runtime_error` if the stream fails.
  * `logDelete(id)`: Writes the next sequence number, `"DELETE"`, and the vector ID to disk, then calls `flush()`. Throws `std::runtime_error` if the stream fails.
  * `readAll()`: Flushes any buffered output, opens `filepath_` with `std::ifstream`, parses every valid line into a `LogEntry`, updates `nextSeq_` to `maxSeq + 1` (preventing sequence collisions after recovery), and returns the vector of entries.
  * `openForAppend()` *(private)*: Opens `filepath_` with `std::ios::out | std::ios::app` and throws `std::runtime_error` on failure.

---

### 5. `include/VectorEngine.hpp`
The main coordinator class that combines `IVectorIndex`, `IDistanceMetric`, and `WriteAheadLog` via composition and enforces engine-wide invariants (such as vector dimensionality and write-ahead ordering).

* **`class VectorEngine`**
  * `VectorEngine(dimension, index, metric, wal)`: Stores the configured dimension and takes ownership of the three injected components via `std::unique_ptr`. Throws `std::invalid_argument` if `dimension == 0` or any component pointer is null.
  * `insert(id, vec)`: Validates that `id` is non-empty and `vec.size() == dimension_`. Persists via `wal_->logInsert(id, vec)` first, then updates memory via `index_->upsert(id, vec)`.
  * `remove(id)`: Validates that `id` is non-empty. Persists via `wal_->logDelete(id)` first, then removes from memory via `index_->erase(id)`.
  * `search(query, k, observer = nullptr) const`: Validates `query` dimension and delegates to `index_->search(query, k, *metric_, observer)`.
  * `recover()`: Clears `index_`, reads all entries via `wal_->readAll()`, and replays each `INSERT` (checking dimension match) and `DELETE` into `index_`.
  * `setMetric(metric)`: Allows swapping the active distance formula at runtime. Throws `std::invalid_argument` if null.
  * `dimension() const`: Returns the engine's configured vector dimension.
  * `size() const`: Returns the number of vectors currently in the index.
  * `validateDimension(vec) const` *(private)*: Throws `std::invalid_argument` if `vec` is empty or does not match `dimension_`.

---

### 6. `src/main.cpp`
Implements the interactive text-based Command-Line Interface (CLI).

* **`main(int argc, char* argv[])`**
  * Parses optional positional command-line arguments: `dimension` (default `3`), `metricName` (default `"l2"`), and `logPath` (default `"vectorforge.wal"`).
  * Constructs a `VectorEngine` with a `FlatVectorIndex`, a factory-created metric, and a `WriteAheadLog`.
  * Runs a Read-Eval-Print Loop (REPL) reading lines from `std::cin` and dispatching:
    * `INSERT <id> <v1> ... <vn>` → calls `engine.insert()`
    * `DELETE <id>` → calls `engine.remove()`
    * `SEARCH <k> <q1> ... <qn>` → calls `engine.search()` and prints `id : distance`
    * `RECOVER` → calls `engine.recover()`
    * `QUIT` → exits the loop cleanly
  * Catches `std::exception` per command so invalid user input prints an error without crashing the CLI.

---

### 7. `tests/test_engine.cpp`
A self-contained automated test suite using standard `<cassert>` checks. Each test uses a temporary `.wal` file that is cleaned up automatically after execution.

* **`approxEqual(double a, double b, double eps = 1e-6)`**: Helper for comparing floating-point values within a tolerance.
* **`testDistanceMetrics()`**: Verifies `L2Distance`, `CosineDistance`, and `DotProductDistance` against hand-calculated values, and confirms that passing a zero-length vector to `CosineDistance` throws `std::invalid_argument`.
* **`testTopKSearch()`**: Inserts 25 vectors, verifies that Top-3 and Top-5 queries return the exact closest IDs in sorted order, and tests `RecordingSearchObserver` to confirm all 25 vectors were visited.
* **`testUpdateAndDelete()`**: Verifies that re-inserting an existing ID overwrites its coordinates (changing search rankings) and that deleting an ID removes it from future search results.
* **`testEdgeCases()`**: Tests searching an empty engine, deleting a non-existent ID, `k = 0`, `k > size()`, and dimension mismatches on both `insert()` and `search()`.
* **`testCrashRecovery()`**: Inserts 5 vectors, deletes 2, captures the Top-5 search results, destroys the `VectorEngine` (simulating a crash/restart), creates a brand-new `VectorEngine` pointing to the same WAL file, runs `recover()`, and asserts that the recovered search results match the pre-crash results identically.
* **`main()`**: Runs all five test suites sequentially and prints `[PASS]` for each.

---

## Build & Run Instructions

### Prerequisites
* A C++17-compatible compiler (`g++` 7+, `clang++` 5+, or MSVC 2017+)

### Build the CLI
```bash
g++ -std=c++17 -Wall -Wextra -Iinclude src/main.cpp -o vectorforge
```

### Run the CLI
```bash
# Syntax: ./vectorforge [dimension] [metric: l2|cosine|dot] [wal_file]
./vectorforge 3 l2 data.wal
```
If arguments are omitted, the CLI defaults to dimension `3`, metric `l2`, and log file `vectorforge.wal`.

### Build & Run Automated Tests
```bash
g++ -std=c++17 -Wall -Wextra -Iinclude tests/test_engine.cpp -o test_engine
./test_engine
```

---

## CLI Usage & Example Session

```text
$ ./vectorforge 3 l2 demo.wal
Mini-VectorForge started (dim=3, metric=l2, log=demo.wal)
Commands: INSERT <id> <v1..vn> | DELETE <id> | SEARCH <k> <q1..qn> | RECOVER | QUIT
> INSERT v1 1.0 2.0 3.0
OK (inserted v1)
> INSERT v2 4.0 5.0 6.0
OK (inserted v2)
> INSERT v3 1.1 2.1 2.9
OK (inserted v3)
> SEARCH 2 1.0 2.0 3.0
v1 : 0
v3 : 0.173205
> DELETE v1
OK (deleted v1)
> QUIT

# Restart the program using the same WAL file and recover state:
$ ./vectorforge 3 l2 demo.wal
Mini-VectorForge started (dim=3, metric=l2, log=demo.wal)
Commands: INSERT <id> <v1..vn> | DELETE <id> | SEARCH <k> <q1..qn> | RECOVER | QUIT
> RECOVER
OK (recovered 2 vectors)
> SEARCH 2 1.0 2.0 3.0
v3 : 0.173205
v2 : 5.19615
> QUIT
```

---

## Automated Test Suite

Running `./test_engine` produces the following output when all checks pass:

```text
[PASS] testDistanceMetrics
[PASS] testTopKSearch (including observer)
[PASS] testUpdateAndDelete
[PASS] testEdgeCases
[PASS] testCrashRecovery
All tests passed!
```