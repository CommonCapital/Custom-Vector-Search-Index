// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <ostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vecindex/distance.hpp>

namespace vecindex {

using Id = std::uint64_t;

enum class Metric : std::uint32_t {
    cosine,         ///< 1 - cosine similarity: 0 for the same direction, 2 for opposite.
    squared_l2,     ///< Squared Euclidean distance.
    inner_product,  ///< Negated dot product, so that smaller is still better.
};

struct Config {
    std::size_t dimensions = 0;
    Metric metric = Metric::cosine;
    /// Links per vector. More gives better accuracy but uses more memory. 8 to 48 is usual.
    std::size_t links = 16;
    /// Effort spent on each add(). More gives a better index but takes longer to build.
    std::size_t build_effort = 200;
    std::uint64_t seed = 1;
};

struct Match {
    Id id = 0;
    float distance = 0;  ///< Smaller is closer. See Metric.
    friend bool operator==(const Match&, const Match&) = default;
};

/// Approximate nearest-neighbour search with a Hierarchical Navigable Small World
/// graph (Malkov and Yashunin, 2016).
///
/// Any number of threads may call const functions at the same time. Functions that
/// change the index need exclusive access. Invalid arguments throw
/// std::invalid_argument and leave the index unchanged. If memory runs out during
/// add(), the index must not be used any more.
class Index {
public:
    explicit Index(const Config& config) : config_(validated(config)), random_(config.seed) {}

    /// Adds a vector. The id must not be in the index.
    void add(Id id, std::span<const float> vector) {
        if (nodes_.contains(id)) throw std::invalid_argument("vecindex: this id is already used");
        if (ids_.size() >= max_nodes) throw std::length_error("vecindex: the index is full");
        const std::vector<float> prepared = prepare(vector);
        const Node original = find_equal(prepared.data());
        const std::uint8_t level = original == none ? random_level() : std::uint8_t{0};

        const auto node = static_cast<Node>(ids_.size());
        ids_.push_back(id);
        removed_.push_back(0);
        levels_.push_back(level);
        vectors_.insert(vectors_.end(), prepared.begin(), prepared.end());
        base_links_.resize(base_links_.size() + base_stride(), 0);
        upper_start_.push_back(upper_links_.size());
        upper_links_.resize(upper_links_.size() + level * upper_stride(), 0);
        nodes_.emplace(id, node);
        link_equal(node, original);

        if (node == 0 || original != none) return;
        connect(node);
        if (level > levels_[entry_]) entry_ = node;
    }

    /// Removes a vector from all results and returns whether it was there. It keeps
    /// its memory and still guides searches until compact() is called.
    bool remove(Id id) {
        const auto found = nodes_.find(id);
        if (found == nodes_.end()) return false;
        removed_[found->second] = 1;
        nodes_.erase(found);
        return true;
    }

    /// Rebuilds the index without its removed vectors. Takes as long as adding all the
    /// others again, and is worth it once a large share has been removed.
    void compact() {
        Index fresh(config_);
        fresh.reserve(size());
        for (Node n = 0; n < ids_.size(); ++n) {
            if (!removed_[n]) fresh.add(ids_[n], {vector(n), config_.dimensions});
        }
        *this = std::move(fresh);
    }

    /// Returns the k closest vectors, closest first. `effort` is how many candidates to
    /// keep while searching: more is slower but misses fewer. At least k are kept.
    std::vector<Match> search(std::span<const float> query, std::size_t k,
                              std::size_t effort = 64) const {
        return search(query, k, effort, [](Id) { return true; });
    }

    /// As above, but only returns vectors whose id `accept` returns true for. The fewer
    /// it accepts, the longer the search takes, up to visiting the whole index.
    template <typename Accept>
        requires std::is_invocable_r_v<bool, Accept&, Id>
    std::vector<Match> search(std::span<const float> query, std::size_t k, std::size_t effort,
                              Accept&& accept) const {
        const std::vector<float> q = prepare(query);
        effort = std::max(effort, k);
        if (k == 0 || size() == 0) return {};
        if (effort >= ids_.size()) return scan(q.data(), k, accept);

        const ScratchLease scratch(*scratch_);
        Candidate start{distance_to(q.data(), entry_), entry_};
        for (int level = levels_[entry_]; level > 0; --level) {
            start = descend(q.data(), start, level);
        }
        explore(q.data(), start, 0, effort, *scratch, [&](Node n, const auto& emit) {
            for (; n != none; n = next_equal_[n]) {
                if (!removed_[n] && accept(ids_[n])) emit(n);
            }
        });
        return to_matches(scratch->best, k);
    }

    /// Compares the query with every vector. Slow, but always right.
    std::vector<Match> search_exact(std::span<const float> query, std::size_t k) const {
        const std::vector<float> q = prepare(query);
        if (k == 0) return {};
        return scan(q.data(), k, [](Id) { return true; });
    }

    bool contains(Id id) const { return nodes_.contains(id); }
    std::size_t size() const { return nodes_.size(); }
    std::size_t removed_count() const { return ids_.size() - nodes_.size(); }
    const Config& config() const { return config_; }

    void reserve(std::size_t count) {
        ids_.reserve(count);
        removed_.reserve(count);
        levels_.reserve(count);
        vectors_.reserve(count * config_.dimensions);
        base_links_.reserve(count * base_stride());
        upper_start_.reserve(count);
        next_equal_.reserve(count);
        nodes_.reserve(count);
        by_content_.reserve(count);
    }

    /// Approximate memory in use, in bytes.
    std::size_t memory_usage() const {
        return ids_.capacity() * sizeof(Id) + removed_.capacity() + levels_.capacity() +
               vectors_.capacity() * sizeof(float) +
               (base_links_.capacity() + upper_links_.capacity()) * sizeof(Node) +
               upper_start_.capacity() * sizeof(std::size_t) +
               next_equal_.capacity() * sizeof(Node) +
               (nodes_.size() + by_content_.size()) *
                   (sizeof(std::pair<Id, Node>) + 2 * sizeof(void*)) +
               (nodes_.bucket_count() + by_content_.bucket_count()) * sizeof(void*);
    }

    /// Writes the index in a format that load() reads on any little-endian machine.
    void save(std::ostream& out) const {
        write(out, magic);
        for (const std::uint64_t field :
             {std::uint64_t{config_.dimensions}, std::uint64_t(config_.metric),
              std::uint64_t{config_.links}, std::uint64_t{config_.build_effort}, config_.seed,
              random_, std::uint64_t{ids_.size()}, std::uint64_t{entry_},
              std::uint64_t{upper_links_.size()}}) {
            write(out, field);
        }
        write_all(out, ids_);
        write_all(out, removed_);
        write_all(out, levels_);
        write_all(out, vectors_);
        write_all(out, base_links_);
        write_all(out, upper_links_);
        if (!out) throw std::runtime_error("vecindex: could not write the index");
    }

    /// Reads an index written by save(). The data is checked completely, so a damaged
    /// file throws std::runtime_error or gives an index that is safe to use.
    static Index load(std::istream& in) {
        const auto check = [](bool ok) {
            if (!ok) throw std::runtime_error("vecindex: not a valid index file");
        };
        check(read<std::uint64_t>(in) == magic);
        std::uint64_t fields[9];
        for (std::uint64_t& field : fields) field = read<std::uint64_t>(in);
        const auto [dimensions, metric, links, effort, seed, random, count, entry, upper] = fields;
        check(metric <= std::uint64_t(Metric::inner_product) && count < max_nodes);
        check(count == 0 ? entry == 0 : entry < count);
        Config config{static_cast<std::size_t>(dimensions), Metric(metric),
                      static_cast<std::size_t>(links), static_cast<std::size_t>(effort), seed};
        try {
            (void)validated(config);
        } catch (const std::invalid_argument&) {
            check(false);
        }

        Index index(config);
        const auto n = static_cast<std::size_t>(count);
        index.random_ = random;
        index.entry_ = static_cast<Node>(entry);
        read_all(in, index.ids_, n);
        read_all(in, index.removed_, n);
        read_all(in, index.levels_, n);
        std::size_t upper_size = 0;
        for (std::size_t i = 0; i < n; ++i) {
            check(index.removed_[i] <= 1 && index.levels_[i] <= max_level);
            check(index.levels_[i] <= index.levels_[index.entry_]);
            index.upper_start_.push_back(upper_size);
            upper_size += index.levels_[i] * index.upper_stride();
        }
        check(upper == upper_size);
        read_all(in, index.vectors_, n * config.dimensions);
        read_all(in, index.base_links_, n * index.base_stride());
        read_all(in, index.upper_links_, upper_size);

        check(std::all_of(index.vectors_.begin(), index.vectors_.end(),
                          [](float v) { return std::isfinite(v); }));
        for (Node node = 0; node < n; ++node) {
            for (int level = 0; level <= index.levels_[node]; ++level) {
                const Node* list = index.links(node, level);
                check(list[0] <= index.max_links(level));
                for (const Node other : std::span(list + 1, list[0])) {
                    check(other < n && index.levels_[other] >= level);
                }
            }
            index.link_equal(node, index.find_equal(index.vector(node)));
            if (!index.removed_[node]) check(index.nodes_.emplace(index.ids_[node], node).second);
        }
        return index;
    }

private:
    using Node = std::uint32_t;

    static constexpr Node none = std::numeric_limits<Node>::max();
    static constexpr std::size_t max_nodes = none;
    static constexpr int max_level = 30;
    static constexpr std::uint64_t magic = 0x3130584449434556;  // "VECIDX01"
    static_assert(std::endian::native == std::endian::little,
                  "The file format needs a little-endian machine");

    struct Candidate {
        float distance;
        Node node;
        // Ties are broken by age, which keeps results the same on every run.
        friend bool operator<(const Candidate& a, const Candidate& b) {
            return a.distance != b.distance ? a.distance < b.distance : a.node < b.node;
        }
        friend bool operator>(const Candidate& a, const Candidate& b) { return b < a; }
    };

    // Working memory for one search, reused between searches.
    struct Scratch {
        std::vector<std::uint32_t> seen;  // Equal to `round` for nodes already visited.
        std::uint32_t round = 0;
        std::vector<Candidate> frontier;  // Min-heap of nodes to expand.
        std::vector<Candidate> best;      // Max-heap of the closest accepted nodes.

        void begin(std::size_t nodes) {
            if (seen.size() < nodes) seen.resize(nodes, 0);
            if (++round == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                round = 1;
            }
            frontier.clear();
            best.clear();
        }
        bool visit(Node n) { return std::exchange(seen[n], round) != round; }
    };
    struct ScratchPool {
        std::mutex mutex;
        std::vector<std::unique_ptr<Scratch>> idle;
        std::size_t created = 0;
    };
    class ScratchLease {
    public:
        explicit ScratchLease(ScratchPool& pool) : pool_(pool) {
            const std::lock_guard lock(pool_.mutex);
            if (pool_.idle.empty()) {
                scratch_ = std::make_unique<Scratch>();
                pool_.idle.reserve(++pool_.created);  // So that returning it cannot fail.
            } else {
                scratch_ = std::move(pool_.idle.back());
                pool_.idle.pop_back();
            }
        }
        ~ScratchLease() {
            const std::lock_guard lock(pool_.mutex);
            pool_.idle.push_back(std::move(scratch_));
        }
        ScratchLease(const ScratchLease&) = delete;
        ScratchLease& operator=(const ScratchLease&) = delete;
        Scratch& operator*() const { return *scratch_; }
        Scratch* operator->() const { return scratch_.get(); }

    private:
        ScratchPool& pool_;
        std::unique_ptr<Scratch> scratch_;
    };

    static const Config& validated(const Config& c) {
        const auto require = [](bool ok, const char* message) {
            if (!ok) throw std::invalid_argument(message);
        };
        require(c.dimensions >= 1 && c.dimensions <= 65536,
                "vecindex: dimensions must be from 1 to 65536");
        require(c.links >= 2 && c.links <= 256, "vecindex: links must be from 2 to 256");
        require(c.build_effort >= c.links && c.build_effort <= 100000,
                "vecindex: build_effort must be from links to 100000");
        return c;
    }

    std::vector<float> prepare(std::span<const float> v) const {
        if (v.size() != config_.dimensions) {
            throw std::invalid_argument("vecindex: the vector has the wrong number of dimensions");
        }
        if (!std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("vecindex: the vector must be finite");
        }
        std::vector<float> out(v.begin(), v.end());
        for (float& x : out) x += 0.0f;  // Turns -0 into 0, so that equal means same bytes.
        if (config_.metric == Metric::cosine) {
            double sum = 0;  // Cannot overflow, unlike a float sum of squares.
            for (const float x : v) sum += double(x) * double(x);
            if (sum == 0) {
                throw std::invalid_argument("vecindex: a zero vector has no direction to compare");
            }
            const double scale = 1 / std::sqrt(sum);
            for (float& x : out) x = static_cast<float>(x * scale);
        }
        return out;
    }

    // Only the first of several equal vectors joins the graph, and the others are
    // listed behind it. Otherwise a large group of equal vectors would link only to
    // each other and cut the graph apart.
    static std::uint64_t hash_of(const float* v, std::size_t size) {
        std::uint64_t hash = 0;
        for (std::size_t i = 0; i < size; ++i) {
            hash = (hash ^ std::bit_cast<std::uint32_t>(v[i])) * 0x9E3779B97F4A7C15u;
            hash ^= hash >> 32;
        }
        return hash;
    }
    Node find_equal(const float* v) const {
        const auto found = by_content_.find(hash_of(v, config_.dimensions));
        if (found == by_content_.end()) return none;
        return std::equal(v, v + config_.dimensions, vector(found->second)) ? found->second : none;
    }
    void link_equal(Node node, Node original) {
        next_equal_.push_back(none);
        if (original == none) {
            by_content_.emplace(hash_of(vector(node), config_.dimensions), node);
        } else {
            next_equal_[node] = std::exchange(next_equal_[original], node);
        }
    }

    // SplitMix64. Each level is reached by one in `links` of the nodes below it.
    std::uint8_t random_level() {
        std::uint8_t level = 0;
        for (; level < max_level; ++level) {
            std::uint64_t z = (random_ += 0x9E3779B97F4A7C15u);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
            z ^= z >> 31;
            if (z % config_.links != 0) break;
        }
        return level;
    }

    // Link lists hold a count followed by that many nodes. The bottom level, which has
    // every node, allows twice as many links as the others.
    std::size_t max_links(int level) const { return level == 0 ? 2 * config_.links : config_.links; }
    std::size_t base_stride() const { return 1 + 2 * config_.links; }
    std::size_t upper_stride() const { return 1 + config_.links; }
    const Node* links(Node n, int level) const {
        if (level == 0) return base_links_.data() + n * base_stride();
        return upper_links_.data() + upper_start_[n] +
               static_cast<std::size_t>(level - 1) * upper_stride();
    }
    Node* links(Node n, int level) { return const_cast<Node*>(std::as_const(*this).links(n, level)); }

    const float* vector(Node n) const { return vectors_.data() + n * config_.dimensions; }
    float distance(const float* a, const float* b) const {
        switch (config_.metric) {
            case Metric::cosine: return 1 - detail::dot(a, b, config_.dimensions);
            case Metric::squared_l2: return detail::squared_l2(a, b, config_.dimensions);
            case Metric::inner_product: break;
        }
        return -detail::dot(a, b, config_.dimensions);
    }
    float distance_to(const float* query, Node n) const { return distance(query, vector(n)); }

    /// Follows links on one level to ever closer nodes until there is none.
    Candidate descend(const float* query, Candidate at, int level) const {
        for (bool moved = true; moved;) {
            moved = false;
            const Node* list = links(at.node, level);
            for (const Node n : std::span(list + 1, list[0])) {
                const Candidate next{distance_to(query, n), n};
                if (next < at) {
                    at = next;
                    moved = true;
                }
            }
        }
        return at;
    }

    /// Adds to a max-heap of the `limit` smallest candidates.
    static void keep_best(std::vector<Candidate>& best, std::size_t limit, const Candidate& c) {
        if (best.size() == limit) {
            if (!(c < best.front())) return;
            std::pop_heap(best.begin(), best.end());
            best.pop_back();
        }
        best.push_back(c);
        std::push_heap(best.begin(), best.end());
    }

    /// Leaves the `effort` closest results in scratch.best. For each node it reaches,
    /// it calls `results(node, emit)`, which calls emit(n) for every n to include.
    template <typename Results>
    void explore(const float* query, Candidate start, int level, std::size_t effort,
                 Scratch& scratch, Results&& results) const {
        auto& [seen, round, frontier, best] = scratch;
        scratch.begin(ids_.size());
        const auto consider = [&](const Candidate& c) {
            if (best.size() == effort && !(c < best.front())) return;
            frontier.push_back(c);
            std::push_heap(frontier.begin(), frontier.end(), std::greater<>());
            results(c.node, [&](Node n) { keep_best(best, effort, {c.distance, n}); });
        };
        scratch.visit(start.node);
        consider(start);
        while (!frontier.empty()) {
            std::pop_heap(frontier.begin(), frontier.end(), std::greater<>());
            const Candidate closest = frontier.back();
            frontier.pop_back();
            if (best.size() == effort && best.front() < closest) break;
            const Node* list = links(closest.node, level);
            const std::span neighbours(list + 1, list[0]);
            for (const Node n : neighbours) detail::prefetch(vector(n));
            for (const Node n : neighbours) {
                if (scratch.visit(n)) consider({distance_to(query, n), n});
            }
        }
    }

    /// Picks up to `limit` of the candidates, which must be sorted. One that is closer to
    /// a node already picked than to the centre is skipped: it can be reached through
    /// that node, and the link is better spent on another direction.
    std::vector<Candidate> choose_links(const std::vector<Candidate>& sorted,
                                        std::size_t limit) const {
        std::vector<Candidate> chosen;
        chosen.reserve(limit);
        for (const Candidate& c : sorted) {
            if (chosen.size() == limit) break;
            const bool useful = std::all_of(chosen.begin(), chosen.end(), [&](const Candidate& o) {
                return distance_to(vector(c.node), o.node) >= c.distance;
            });
            if (useful) chosen.push_back(c);
        }
        return chosen;
    }

    void connect(Node node) {
        const float* v = vector(node);
        const int top = levels_[entry_];
        Candidate start{distance_to(v, entry_), entry_};
        for (int level = top; level > levels_[node]; --level) start = descend(v, start, level);

        const ScratchLease scratch(*scratch_);
        for (int level = std::min<int>(top, levels_[node]); level >= 0; --level) {
            explore(v, start, level, config_.build_effort, *scratch,
                    [](Node n, const auto& emit) { emit(n); });
            std::vector<Candidate>& near = scratch->best;
            std::sort_heap(near.begin(), near.end());
            start = near.front();
            for (const Candidate& c : choose_links(near, config_.links)) {
                append_link(node, level, c);
                append_link(c.node, level, {c.distance, node});
            }
        }
    }

    void append_link(Node from, int level, Candidate to) {
        Node* list = links(from, level);
        if (list[0] < max_links(level)) {
            list[++list[0]] = to.node;
            return;
        }
        // Full: choose again from the present links and the new one.
        std::vector<Candidate> all{to};
        for (const Node n : std::span(list + 1, list[0])) {
            all.push_back({distance_to(vector(from), n), n});
        }
        std::sort(all.begin(), all.end());
        const std::vector<Candidate> chosen = choose_links(all, max_links(level));
        list[0] = static_cast<Node>(chosen.size());
        for (std::size_t i = 0; i < chosen.size(); ++i) list[i + 1] = chosen[i].node;
    }

    template <typename Accept>
    std::vector<Match> scan(const float* query, std::size_t k, Accept&& accept) const {
        std::vector<Candidate> best;
        for (Node n = 0; n < ids_.size(); ++n) {
            if (removed_[n] || !accept(ids_[n])) continue;
            keep_best(best, k, {distance_to(query, n), n});
        }
        return to_matches(best, k);
    }

    std::vector<Match> to_matches(std::vector<Candidate>& found, std::size_t k) const {
        std::sort(found.begin(), found.end());
        found.resize(std::min(found.size(), k));
        std::vector<Match> out;
        out.reserve(found.size());
        for (const Candidate& c : found) out.push_back({ids_[c.node], c.distance});
        return out;
    }

    template <typename T>
    static void write(std::ostream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof value);
    }
    template <typename T>
    static void write_all(std::ostream& out, const std::vector<T>& values) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    }
    template <typename T>
    static T read(std::istream& in) {
        T value{};
        if (!in.read(reinterpret_cast<char*>(&value), sizeof value)) {
            throw std::runtime_error("vecindex: the index file is incomplete");
        }
        return value;
    }
    // Reads in steps, so that a false count in a damaged file runs into the end of the
    // file instead of reserving a huge amount of memory.
    template <typename T>
    static void read_all(std::istream& in, std::vector<T>& out, std::size_t count) {
        constexpr std::size_t step = 1 << 20;
        while (out.size() < count) {
            const std::size_t start = out.size();
            const std::size_t size = std::min(step, count - start);
            out.resize(start + size);
            if (!in.read(reinterpret_cast<char*>(out.data() + start),
                         static_cast<std::streamsize>(size * sizeof(T)))) {
                throw std::runtime_error("vecindex: the index file is incomplete");
            }
        }
    }

    Config config_;
    std::uint64_t random_;
    Node entry_ = 0;  // A node on the highest level, where every search starts.

    // Indexed by node, in the order they were added.
    std::vector<Id> ids_;
    std::vector<std::uint8_t> removed_;
    std::vector<std::uint8_t> levels_;
    std::vector<float> vectors_;
    std::vector<Node> base_links_;
    std::vector<std::size_t> upper_start_;  // Where a node's lists start in upper_links_.
    std::vector<Node> upper_links_;

    std::vector<Node> next_equal_;  // The next node with an equal vector, or none.

    std::unordered_map<Id, Node> nodes_;  // Without removed vectors.
    std::unordered_map<std::uint64_t, Node> by_content_;  // First node by hash_of(vector).
    std::unique_ptr<ScratchPool> scratch_ = std::make_unique<ScratchPool>();
};

}  // namespace vecindex
