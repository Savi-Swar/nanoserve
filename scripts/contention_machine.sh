#!/usr/bin/env bash
# Freelist contention on a machine that names itself.
#
# results/contention.txt, the first run of cpp/bench_contention.cpp, records
# no machine. This prints the CPU, the online CPU count, the kernel, the OS
# and the compiler first, then builds the bench and runs it RUNS times, with
# the load average after each run. Commit the output as it is.
#
#   bash scripts/contention_machine.sh [RUNS=5] [MAX_THREADS=8]
set -euo pipefail
runs=${1:-5}
threads=${2:-8}
cd "$(dirname "$0")/.."

echo "== machine"
lscpu | grep -E '^(Architecture|CPU\(s\)|Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|Hypervisor vendor|L3 cache):' | tr -s ' '
echo "online CPUs: $(nproc)"
echo "kernel: $(uname -srm)"
echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
echo "compiler: $(c++ --version | head -1)"
echo "build: c++ -O3 -std=c++17 -pthread cpp/bench_contention.cpp"
echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
c++ -O3 -std=c++17 -pthread cpp/bench_contention.cpp -o bench_contention
for i in $(seq 1 "$runs"); do
    echo "== run $i"
    ./bench_contention "$threads"
    echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)"
done
