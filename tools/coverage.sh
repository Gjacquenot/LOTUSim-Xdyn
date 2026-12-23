#!/bin/sh
# Line coverage of xdyn's and SSC's own code by the unit suites, from the -Ddebug build.
#
#   sh tools/coverage.sh build/x86_64-linux-gnu-debug   -> build/coverage/index.html
#
# GTEST_FILTER narrows the two GoogleTest suites.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
bin=$(CDPATH= cd -- "$1/bin" && pwd)
out=$root/build/coverage
# The suites write their fixtures where they run from.
scratch=$root/build/scratch/coverage
rm -rf "$out" "$scratch"
mkdir -p "$out/runs" "$scratch"
cd "$scratch"

# --skip-solibs: kcov's preload library is built against a newer glibc than the suites link.
run() {
    suite=$1
    echo "--- $suite"
    kcov --skip-solibs \
        --include-path="$root/xdyn,$root/ssc" \
        --exclude-pattern=/unit_tests/,/cli/tests.zig,/run_all_tests.cpp \
        "$out/runs/$suite" "$bin/$suite"
}

run run_all_tests
run run_cli_tests
run run_ssc_tests

kcov --merge "$out" "$out/runs/run_all_tests" "$out/runs/run_cli_tests" "$out/runs/run_ssc_tests"
rm -rf "$out/runs"

# The totals are the report's only keys indented by two spaces; the rest are per file.
total() { sed -n "s/^  \"$1\": \"*\([0-9.]*\).*/\1/p" "$out/kcov-merged/coverage.json"; }
echo "Line coverage: $(total percent_covered)% ($(total covered_lines) of $(total total_lines) lines)" |
    tee "$out/summary.txt"
