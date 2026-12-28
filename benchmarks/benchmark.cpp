// SPDX-License-Identifier: MIT
//
// Measures search speed at different accuracies. Usage: benchmark [vectors] [dimensions]
//
// The data is artificial: vectors with 24 underlying degrees of freedom plus noise.
// Like real embeddings, and unlike plain random vectors, they have some structure.
#include <vecindex/index.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <thread>
#include <vector>

using namespace vecindex;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class Generator {
public:
    explicit Generator(std::size_t dimensions) : basis_(hidden * dimensions) {
        for (float& x : basis_) x = normal_(random_);
    }
    std::vector<float> next() {
        const std::size_t dimensions = basis_.size() / hidden;
        std::vector<float> v(dimensions);
        for (std::size_t h = 0; h < hidden; ++h) {
            const float weight = normal_(random_);
            for (std::size_t i = 0; i < dimensions; ++i) v[i] += weight * basis_[h * dimensions + i];
        }
        for (float& x : v) x += 0.5f * normal_(random_);
        return v;
    }

private:
    static constexpr std::size_t hidden = 24;
    std::mt19937 random_{7};
    std::normal_distribution<float> normal_;
    std::vector<float> basis_;
};

}  // namespace

int main(int argc, char** argv) {
    const std::size_t count = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 50000;
    const std::size_t dimensions = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 384;
    constexpr std::size_t query_count = 1000, k = 10;
    if (count < k || dimensions == 0) return 1;

    Generator generator(dimensions);
    std::vector<std::vector<float>> vectors, queries;
    for (std::size_t i = 0; i < count; ++i) vectors.push_back(generator.next());
    for (std::size_t i = 0; i < query_count; ++i) queries.push_back(generator.next());

    Index index({.dimensions = dimensions});
    index.reserve(count);
    auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) index.add(i, vectors[i]);
    const double build = seconds_since(start);
    std::printf("%zu vectors, %zu dimensions, cosine\n", count, dimensions);
    std::printf("build: %.1f s (%.0f vectors/s, one thread), memory: %.0f MB (vectors alone: %.0f)\n\n",
                build, double(count) / build, double(index.memory_usage()) / 1e6,
                double(count * dimensions * sizeof(float)) / 1e6);

    std::vector<std::set<Id>> truth(query_count);
    start = Clock::now();
    for (std::size_t i = 0; i < query_count; ++i) {
        for (const Match& m : index.search_exact(queries[i], k)) truth[i].insert(m.id);
    }
    const double exact = seconds_since(start) / query_count;
    std::printf("%-8s %9s %12s %12s %9s\n", "effort", "recall", "ms/query", "queries/s", "speedup");
    std::printf("%-8s %8.1f%% %12.3f %12.0f %8.0fx\n", "exact", 100.0, exact * 1e3, 1 / exact, 1.0);

    for (const std::size_t effort : {10u, 20u, 40u, 64u, 100u, 200u, 400u}) {
        std::size_t found = 0;
        for (std::size_t i = 0; i < query_count; ++i) {
            for (const Match& m : index.search(queries[i], k, effort)) found += truth[i].count(m.id);
        }
        int rounds = 0;
        start = Clock::now();
        double elapsed = 0;
        for (; elapsed < 0.5; elapsed = seconds_since(start), ++rounds) {
            for (const auto& q : queries) (void)index.search(q, k, effort);
        }
        const double each = elapsed / (rounds * double(query_count));
        std::printf("%-8zu %8.1f%% %12.3f %12.0f %8.0fx\n", effort,
                    100.0 * double(found) / double(query_count * k), each * 1e3, 1 / each,
                    exact / each);
    }

    std::printf("\neffort 64 on several threads\n");
    for (const unsigned threads : {1u, 2u, 4u, 8u}) {
        std::vector<std::thread> pool;
        start = Clock::now();
        for (unsigned t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                for (int round = 0; round < 3; ++round)
                    for (const auto& q : queries) (void)index.search(q, k, 64);
            });
        }
        for (std::thread& t : pool) t.join();
        std::printf("%u threads: %.0f queries/s\n", threads,
                    3.0 * double(query_count) * threads / seconds_since(start));
    }
}
