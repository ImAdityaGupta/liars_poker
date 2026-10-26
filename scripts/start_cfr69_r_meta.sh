#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
g++ -O3 -std=c++17 -shared -fPIC -fopenmp scripts/native/cfr69_four_store.cpp -o artifacts/cfr69_four_store.so
g++ -O3 -std=c++17 -shared -fPIC -march=native scripts/native/cfr69_d1_score.cpp -o artifacts/cfr69_d1_score_pilot.so
exec /venv/main/bin/python -u scripts/run_cfr69_r_meta.py "$@"
