# vecindex

Finds the most similar vectors in a collection, inside your own program. It is meant
for the retrieval step of local RAG pipelines, semantic search and recommendations,
where a separate vector database would be too much. Header-only C++20 with no
dependencies.

It uses HNSW (Hierarchical Navigable Small World graphs): instead of comparing a query
with every vector, it follows links towards the closest ones. That is much faster, and
occasionally misses a match. You choose the balance.

## Use it

```cpp
#include <vecindex/index.hpp>

#include <cstdio>
#include <vector>

int main() {
    vecindex::Index index({.dimensions = 3});  // Cosine distance by default

    index.add(1, std::vector<float>{1.0f, 0.0f, 0.1f});
    index.add(2, std::vector<float>{0.0f, 1.0f, 0.0f});
    index.add(3, std::vector<float>{0.9f, 0.2f, 0.0f});

    for (const auto& match : index.search(std::vector<float>{1.0f, 0.1f, 0.0f}, 2)) {
        std::printf("id %llu, distance %.3f\n", static_cast<unsigned long long>(match.id),
                    static_cast<double>(match.distance));
    }
}
```

The vectors come from an embedding model of your choice; this library does not create
them. Keep the texts yourself and use their ids here.

| Function | What it does |
| --- | --- |
| `add(id, vector)` | Adds a vector |
| `search(query, k, effort)` | Finds about the k closest |
| `search(query, k, effort, accept)` | Only considers ids that `accept(id)` allows |
| `search_exact(query, k)` | Compares with every vector: slow, always right |
| `remove(id)`, `compact()` | Removes a vector; frees the memory of removed ones |
| `save(stream)`, `Index::load(stream)` | Stores the index; open files in binary mode |

`examples/documents.cpp` is a small document search. With CMake, copy or submodule this
folder and link `vecindex::vecindex`, or install it and use `find_package(vecindex 0.1)`.

## Speed and accuracy

100,000 vectors with 384 dimensions, the 10 closest per query, one thread of an Apple
M1. Recall is the share of the true 10 closest that were found.

| `effort` | Recall | Time per query | Compared with exact search |
| ---: | ---: | ---: | ---: |
| exact | 100% | 4.27 ms | 1x |
| 20 | 73.0% | 0.12 ms | 36x |
| 64 (default) | 94.6% | 0.30 ms | 14x |
| 100 | 98.1% | 0.45 ms | 10x |
| 200 | 99.8% | 0.79 ms | 5x |

- Building took 67 seconds on one thread, and the index used 178 MB, of which 154 MB
  are the vectors themselves.
- Four threads searching together answered 10,300 queries per second at effort 64.
- The advantage grows with the collection. At 20,000 vectors, effort 64 was 5x faster
  than exact search, with 98% recall. Below a few thousand vectors, `search_exact` is
  usually fast enough.

**The data is artificial**, made to have some structure like real embeddings. Recall
depends heavily on the data, so measure it on yours: compare `search` with
`search_exact` for a few hundred queries. If it is too low, raise `effort` first, then
`links` and `build_effort` in `Config`. There is no comparison with other libraries yet.

## Good to know

- Any number of threads can search at once. Adding and removing need exclusive access.
- Removed vectors keep their memory and slow down searches until `compact()`, which
  rebuilds the index.
- A filter that accepts few ids makes the search slower, up to visiting everything.
- Equal vectors are fine, even thousands of them.
- Distances are smaller for closer vectors in every metric: `cosine`, `squared_l2` and
  `inner_product` (negated). Recall is often lower with `inner_product`.
- Files are checked while loading, so a damaged one is rejected or safe to search.
- Everything is held in memory, uncompressed.

## How it is tested

- Recall is compared with exact search for all three metrics.
- Removal, filters, equal vectors, saving, and searching from several threads each have
  tests, which also run under address, undefined-behaviour and thread sanitizers.
- Thousands of randomly damaged files are loaded and searched.
- `tests/mutations.py` puts realistic bugs into the code, one at a time, and fails
  unless the tests notice every one.

Version 0.1 has so far been run only on Apple silicon.

## Credits

The method is from Malkov and Yashunin, *Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs* (2016). See
[CONTRIBUTING.md](CONTRIBUTING.md) to help out. [MIT license](LICENSE).
