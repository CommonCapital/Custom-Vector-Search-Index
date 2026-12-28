# Contributing

Bug reports, fixes, and measurements on real embeddings are welcome.

```bash
cmake -S . -B build -DVECINDEX_WARNINGS_AS_ERRORS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python3 tests/mutations.py
```

- Add a test for each change in behaviour, and a mutation that breaks it.
- For performance changes, include results of `vecindex_benchmark` from before and
  after. Recall matters as much as speed: a faster search that misses more is not an
  improvement.
- The file format is identified by `magic` in `index.hpp`. Change it whenever the
  format changes.

Good places to start: building on several threads, compressed vectors, and Python
bindings.
