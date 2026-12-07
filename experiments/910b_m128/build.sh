#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
g++ -O3 -std=c++17 -pthread -shared -fPIC $(python3 -m pybind11 --includes) -I/usr/local/Ascend/cann/include graph_loader.cpp -L/usr/local/Ascend/cann/lib64 -lascendcl -o m128_loader.so
