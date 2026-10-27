#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
py=/venv/main/bin/python
test -x "$py"
"$py" -m pip install --quiet scipy zstandard
mkdir -p artifacts/cfr69_machine_benchmark
g++ -O3 -std=c++17 -shared -fPIC -march=native scripts/native/cfr69_d1_score.cpp -o artifacts/cfr69_d1_score_pilot.so
g++ -O3 -std=c++17 -shared -fPIC -fopenmp scripts/native/cfr69_four_store.cpp -o artifacts/cfr69_four_store.so
"$py" scripts/check_cfr69_machine_environment.py > artifacts/cfr69_machine_benchmark/environment.json
tmux new-session -d -s cfr69_machine_benchmark "$py -u scripts/benchmark_cfr69_machine.py --kind $1 --hourly $2 > artifacts/cfr69_machine_benchmark/run.log 2>&1"
