#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Checks that the tests can fail.

Puts one realistic bug at a time into copies of the headers and runs the tests on
each. Every bug must be detected. Needs GCC or Clang; set CXX to choose one.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX, DISTANCE = "index.hpp", "distance.hpp"

# Description, file, code to replace (must occur once), replacement
MUTATIONS = [
    ("last few dimensions ignored", DISTANCE, "for (; i < size; ++i) rest", "for (; false; ++i) rest"),
    ("links are one-way", INDEX, "append_link(c.node, level, {c.distance, node});", ""),
    ("links all point the same way", INDEX, "if (useful) chosen.push_back(c);",
     "chosen.push_back(c);"),
    ("search stops too early", INDEX, "if (best.size() == effort && best.front() < closest) break;",
     "if (best.size() > 1 && best.front() < closest) break;"),
    ("removed vectors are returned", INDEX,
     "if (!removed_[n] && accept(ids_[n])) emit(n);", "if (accept(ids_[n])) emit(n);"),
    ("filter is ignored", INDEX, "if (!removed_[n] && accept(ids_[n])) emit(n);",
     "if (!removed_[n]) emit(n);"),
    ("equal vectors join the graph", INDEX, "const Node original = find_equal(prepared.data());",
     "const Node original = none;"),
    ("equal vectors are lost", INDEX, "n = next_equal_[n]) {", "n = none) {"),
    ("queries are not normalised", INDEX, "x = static_cast<float>(x * scale);", "(void)scale;"),
    ("loading forgets removals", INDEX, "if (!index.removed_[node]) check(", "if (true) check("),
    ("loading trusts link targets", INDEX,
     "check(other < n && index.levels_[other] >= level);", "(void)other;"),
    ("saved random state is lost", INDEX, "index.random_ = random;", "(void)random;"),
]


def outcome(number, work):
    _, header, old, new = MUTATIONS[number]
    folder = work / str(number)
    shutil.copytree(ROOT / "include", folder)
    path = folder / "vecindex" / header
    source = path.read_text()
    if source.count(old) != 1:
        return "OUT OF DATE: the code to change was not found once"
    path.write_text(source.replace(old, new))
    program = folder / "tests"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-pthread",
                    "-fsanitize=address", f"-I{folder}",
                    str(ROOT / "tests/tests.cpp"), "-o", str(program)], check=True)
    try:
        run = subprocess.run([str(program)], capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "detected (hang)"
    if run.returncode < 0:
        return "detected (crash)"
    return "detected (failed check)" if run.returncode else "MISSED"


def main():
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda i: outcome(i, pathlib.Path(work)), range(len(MUTATIONS))))
    for mutation, result in zip(MUTATIONS, results):
        print(f"{mutation[0]:38} {result}")
    return 0 if all(r.startswith("detected") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
