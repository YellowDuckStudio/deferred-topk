#!/bin/sh
set -eu
clang++ -O3 -std=c++20 -mmacosx-version-min=15.0 -fno-fast-math -ffp-contract=off -fobjc-arc -dynamiclib -framework Foundation -framework Metal -fblocks src/decode.mm src/rank.cpp -o build/move/gemma.dylib
clang++ -std=c++20 -O3 -mcpu=native -ffp-contract=off -fno-fast-math -DACCELERATE_NEW_LAPACK -dynamiclib -framework Accelerate src/refine.cpp -o refine.dylib
