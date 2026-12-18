#!/bin/sh
set -eu
clang++ -O3 -std=c++20 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -DACCELERATE_NEW_LAPACK -dynamiclib src/precompute.cpp -framework Accelerate -o precompute.dylib
