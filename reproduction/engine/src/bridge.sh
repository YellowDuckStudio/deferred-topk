#!/bin/sh
set -eu
LLAMA=${LLAMA:-../llama.cpp}
clang++ -O3 -std=c++20 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -dynamiclib -I"$LLAMA/src" -I"$LLAMA/include" -I"$LLAMA/ggml/include" src/bridge.cpp -Lbuild/bin -lllama -lggml-base -lggml-cpu -Wl,-rpath,@loader_path -o bridge.dylib
