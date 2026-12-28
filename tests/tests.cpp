// SPDX-License-Identifier: MIT
//
// Usage: tests [name...]   Runs all tests, or those whose name contains an argument.
#include <vecindex/index.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace vecindex;

namespace {

std::atomic<int> failures{0};

struct Test {
    const char* name;
    void (*run)();
};
std::vector<Test>& tests() {
    static std::vector<Test> all;
    return all;
}
struct Register {
    Register(const char* name, void (*run)()) { tests().push_back({name, run}); }
};

#define TEST(name)                               \
    void name();                                 \
    const Register register_##name(#name, name); \
    void name()
#define CHECK(...)                                                       \
    do {                                                                 \
        if (!(__VA_ARGS__) && failures.fetch_add(1) < 20)                \
            std::printf("  line %d: %s\n", __LINE__, #__VA_ARGS__);      \
    } while (false)
#define CHECK_THROWS(expression, exception)                              \
    do {                                                                 \
        bool thrown = false;                                             \
        try {                                                            \
            (void)(expression);                                          \
        } catch (const exception&) {                                     \
            thrown = true;                                               \
        }                                                                \
        if (!thrown && failures.fetch_add(1) < 20)                       \
            std::printf("  line %d: %s should throw\n", __LINE__, #expression); \
    } while (false)

using Vector = std::vector<float>;

// Points around a few centres, roughly how embeddings of related texts are spread.
std::vector<Vector> make_vectors(std::size_t count, std::size_t dimensions, unsigned seed) {
    std::mt19937 random(seed), centre_random(99);
    std::normal_distribution<float> normal;
    std::vector<Vector> centres(20, Vector(dimensions));
    for (Vector& c : centres)
        for (float& x : c) x = normal(centre_random);
    std::vector<Vector> out(count, Vector(dimensions));
    for (Vector& v : out) {
        const Vector& centre = centres[random() % centres.size()];
        for (std::size_t i = 0; i < dimensions; ++i) v[i] = centre[i] + 0.6f * normal(random);
    }
    return out;
}

Index build(const std::vector<Vector>& vectors, Metric metric) {
    Index index({.dimensions = vectors[0].size(), .metric = metric, .build_effort = 100});
    for (std::size_t i = 0; i < vectors.size(); ++i) index.add(i, vectors[i]);
    return index;
}

// The share of the true k nearest that search() finds.
double recall(const Index& index, const std::vector<Vector>& queries, std::size_t k,
              std::size_t effort) {
    std::size_t found = 0, total = 0;
    for (const Vector& q : queries) {
        std::set<Id> truth;
        for (const Match& m : index.search_exact(q, k)) truth.insert(m.id);
        for (const Match& m : index.search(q, k, effort)) found += truth.count(m.id);
        total += truth.size();
    }
    return double(found) / double(total);
}

TEST(distances_match_simple_loops) {
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    for (std::size_t size = 1; size <= 100; ++size) {
        Vector a(size), b(size);
        for (float& x : a) x = normal(random);
        for (float& x : b) x = normal(random);
        double dot = 0, l2 = 0;
        for (std::size_t i = 0; i < size; ++i) {
            dot += double(a[i]) * b[i];
            l2 += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        }
        CHECK(std::abs(detail::dot(a.data(), b.data(), size) - dot) < 1e-4);
        CHECK(std::abs(detail::squared_l2(a.data(), b.data(), size) - l2) < 1e-4 * (1 + l2));
    }
}

TEST(metrics_rank_as_documented) {
    const auto order = [](Metric metric) {
        Index index({.dimensions = 2, .metric = metric});
        index.add(1, Vector{1, 0.1f});  // Nearly the same direction
        index.add(2, Vector{0.2f, 0.2f});  // Closest point
        index.add(3, Vector{9, 9});  // Largest dot product
        return index.search(Vector{0.5f, 0}, 3);
    };
    CHECK(order(Metric::cosine)[0].id == 1);
    const auto l2 = order(Metric::squared_l2);
    CHECK(l2[0].id == 2 && std::abs(l2[0].distance - 0.13f) < 1e-6f);
    const auto ip = order(Metric::inner_product);
    CHECK(ip[0].id == 3 && std::abs(ip[0].distance + 4.5f) < 1e-6f);

    Index cosine({.dimensions = 2});
    cosine.add(1, Vector{3, 0});
    CHECK(std::abs(cosine.search(Vector{5, 0}, 1)[0].distance) < 1e-6f);
    CHECK(std::abs(cosine.search(Vector{-5, 0}, 1)[0].distance - 2) < 1e-6f);
    CHECK(std::abs(cosine.search(Vector{0, 1e30f}, 1)[0].distance - 1) < 1e-6f);
}

void check_recall(Metric metric) {
    const auto vectors = make_vectors(5000, 32, 1);
    const auto queries = make_vectors(200, 32, 2);
    const Index index = build(vectors, metric);
    const double low = recall(index, queries, 10, 10), high = recall(index, queries, 10, 200);
    CHECK(low > 0.6);
    CHECK(high > 0.98);
    CHECK(high > low);
}
TEST(recall_cosine) { check_recall(Metric::cosine); }
TEST(recall_l2) { check_recall(Metric::squared_l2); }
TEST(recall_inner_product) { check_recall(Metric::inner_product); }

TEST(every_vector_can_be_found) {
    const auto vectors = make_vectors(5000, 16, 3);
    const Index index = build(vectors, Metric::squared_l2);
    std::size_t found = 0;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        found += index.search(vectors[i], 1, 100)[0].id == i;
    }
    CHECK(found >= 4990);
}

TEST(many_equal_vectors_do_not_hide_others) {
    Index index({.dimensions = 16, .metric = Metric::squared_l2, .build_effort = 100});
    const auto vectors = make_vectors(2000, 16, 4);
    const Vector same(16, 0.5f);
    for (Id i = 0; i < 2000; ++i) {
        index.add(i, vectors[i]);
        index.add(10000 + i, same);
    }
    const auto matches = index.search(same, 50, 100);
    CHECK(matches.size() == 50);
    for (const Match& m : matches) CHECK(m.id >= 10000 && m.distance == 0);
    std::size_t found = 0;
    for (Id i = 0; i < 2000; ++i) found += index.search(vectors[i], 1, 100)[0].id == i;
    CHECK(found >= 1980);

    // Equal vectors stay separate entries: removing the first leaves the others.
    CHECK(index.remove(10000));
    const auto rest = index.search(same, 3000, 3000);
    CHECK(rest[1998].distance == 0 && rest[1999].distance > 0);
    std::stringstream file;
    index.save(file);
    CHECK(Index::load(file).search(same, 50, 100) == index.search(same, 50, 100));
}

TEST(results_are_sorted_and_complete) {
    const auto vectors = make_vectors(1000, 8, 5);
    const Index index = build(vectors, Metric::squared_l2);
    for (const std::size_t k : {1u, 7u, 100u, 999u, 1000u, 5000u}) {
        const auto matches = index.search(vectors[0], k, 1);
        CHECK(matches.size() == std::min<std::size_t>(k, 1000));
        CHECK(std::is_sorted(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
            return a.distance < b.distance;
        }));
        std::set<Id> ids;
        for (const Match& m : matches) ids.insert(m.id);
        CHECK(ids.size() == matches.size());
    }
    CHECK(index.search(vectors[0], 0).empty());
    CHECK(Index({.dimensions = 8}).search(vectors[0], 5).empty());
}

TEST(removed_vectors_never_come_back) {
    const auto vectors = make_vectors(3000, 16, 6);
    const auto queries = make_vectors(100, 16, 7);
    Index index = build(vectors, Metric::cosine);
    for (Id i = 0; i < 3000; i += 2) CHECK(index.remove(i));
    CHECK(!index.remove(0) && !index.contains(0) && index.contains(1));
    CHECK(index.size() == 1500 && index.removed_count() == 1500);
    const auto check = [&] {
        for (const Vector& q : queries) {
            const auto matches = index.search(q, 10, 100);
            CHECK(matches.size() == 10);
            for (const Match& m : matches) CHECK(m.id % 2 == 1);
        }
        CHECK(recall(index, queries, 10, 100) > 0.95);
    };
    check();
    index.compact();
    CHECK(index.size() == 1500 && index.removed_count() == 0);
    check();
    index.add(0, vectors[0]);  // The id can be used again.
    CHECK(index.search(vectors[0], 1, 100)[0].id == 0);
    for (Id i = 0; i < 3000; ++i) index.remove(i);
    CHECK(index.search(vectors[0], 5).empty());
}

TEST(filters_limit_results) {
    const auto vectors = make_vectors(3000, 16, 8);
    const Index index = build(vectors, Metric::cosine);
    for (const Id divisor : {2u, 10u, 500u, 5000u}) {
        for (std::size_t q = 0; q < 100; ++q) {
            const auto matches =
                index.search(vectors[q], 6, 50, [&](Id id) { return id % divisor == 0; });
            CHECK(matches.size() == (divisor == 5000 ? 1 : 6));
            for (const Match& m : matches) CHECK(m.id % divisor == 0);
        }
    }
}

TEST(saved_index_gives_the_same_results) {
    const auto vectors = make_vectors(2000, 16, 9);
    Index index = build(vectors, Metric::cosine);
    for (Id i = 0; i < 100; ++i) index.remove(i);
    std::stringstream file;
    index.save(file);
    Index loaded = Index::load(file);
    CHECK(loaded.size() == index.size() && loaded.removed_count() == 100);
    // Adding continues exactly as it would have without saving.
    for (Id i = 0; i < 100; ++i) {
        index.add(i, vectors[i]);
        loaded.add(i, vectors[i]);
    }
    for (const Vector& v : vectors) CHECK(index.search(v, 10) == loaded.search(v, 10));
    std::stringstream again, loaded_again;
    index.save(again);
    loaded.save(loaded_again);
    CHECK(again.str() == loaded_again.str());

    std::stringstream empty;
    Index({.dimensions = 3}).save(empty);
    CHECK(Index::load(empty).size() == 0);
}

TEST(damaged_files_are_safe) {
    const auto vectors = make_vectors(300, 4, 10);
    std::stringstream file;
    build(vectors, Metric::squared_l2).save(file);
    const std::string good = file.str();
    for (std::size_t size = 0; size < good.size(); size += 97) {
        std::istringstream in(good.substr(0, size));
        CHECK_THROWS(Index::load(in), std::runtime_error);
    }
    std::mt19937 random(11);
    int rejected = 0;
    for (int round = 0; round < 3000; ++round) {
        std::string bad = good;
        // Half of the time, aim at the header, where damage matters most.
        const std::size_t range = round % 2 == 0 ? 80 : bad.size();
        for (int i = 0; i < 3; ++i) bad[random() % range] = static_cast<char>(random());
        std::istringstream in(bad);
        try {
            const Index index = Index::load(in);
            if (index.config().dimensions != 4) continue;
            (void)index.search(vectors[0], 10, 20);
        } catch (const std::runtime_error&) {
            ++rejected;
        }
    }
    CHECK(rejected > 1000);
}

TEST(bad_arguments_change_nothing) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(Index({.dimensions = 0}), std::invalid_argument);
    CHECK_THROWS(Index({.dimensions = 4, .links = 1}), std::invalid_argument);
    CHECK_THROWS(Index({.dimensions = 4, .links = 16, .build_effort = 8}), std::invalid_argument);
    Index index({.dimensions = 2});
    index.add(1, Vector{1, 2});
    CHECK_THROWS(index.add(1, Vector{1, 2}), std::invalid_argument);
    CHECK_THROWS(index.add(2, Vector{1, 2, 3}), std::invalid_argument);
    CHECK_THROWS(index.add(2, Vector{1, nan}), std::invalid_argument);
    CHECK_THROWS(index.add(2, Vector{0, 0}), std::invalid_argument);
    CHECK_THROWS(index.search(Vector{1}, 1), std::invalid_argument);
    CHECK(index.size() == 1);
}

TEST(threads_can_search_together) {
    const auto vectors = make_vectors(2000, 16, 12);
    const Index index = build(vectors, Metric::cosine);
    std::vector<std::vector<Match>> expected;
    for (const Vector& v : vectors) expected.push_back(index.search(v, 5));
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            for (std::size_t i = 0; i < vectors.size(); ++i) {
                CHECK(index.search(vectors[i], 5) == expected[i]);
            }
        });
    }
    for (std::thread& t : threads) t.join();
}

}  // namespace

int main(int argc, char** argv) {
    int ran = 0;
    for (const Test& test : tests()) {
        const std::string_view name = test.name;
        const bool wanted = argc < 2 || std::any_of(argv + 1, argv + argc, [&](const char* a) {
            return name.find(a) != std::string_view::npos;
        });
        if (!wanted) continue;
        const int before = failures;
        test.run();
        ++ran;
        std::printf("[%s] %s\n", failures == before ? " ok " : "FAIL", test.name);
    }
    std::printf("%d tests, %d failed checks\n", ran, failures.load());
    return ran > 0 && failures == 0 ? 0 : 1;
}
