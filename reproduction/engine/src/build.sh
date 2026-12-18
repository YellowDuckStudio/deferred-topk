#!/bin/sh
set -eu
: "${LLAMA:?Point LLAMA to the pinned llama.cpp checkout}"
PY=${PY:-python3}
if ! [ "$(uname -sm)" = "Darwin arm64" ]; then
    echo 'This measured implementation targets Apple silicon on macOS.' >&2
    exit 2
fi
rev=ce045362e1b7d8ee0302c3f39da47a4e481c9e09
test "$(git -C "$LLAMA" rev-parse HEAD)" = "$rev" || { echo "Expected llama.cpp $rev" >&2; exit 2; }
git -C "$LLAMA" diff --quiet HEAD -- src ggml include || { echo 'The pinned source has local edits.' >&2; exit 2; }
cmake -S "$LLAMA" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path \
    -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_BLAS=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --target llama -j 9
sh src/precompute.sh
sh src/original.sh
sh src/bridge.sh
"$PY" src/last.py
"$PY" src/backend.py
"$PY" src/prefill.py
