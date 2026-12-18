#!/bin/sh
set -eu
clang++ -O3 -std=c++20 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -DACCELERATE_NEW_LAPACK -framework Accelerate -dynamiclib src/original/screen.cpp -Lbuild/bin -lggml-cpu -Wl,-rpath,@loader_path -o screen.dylib
