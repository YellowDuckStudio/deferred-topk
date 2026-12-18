#!/bin/sh
set -eu
: "${LLAMA:?Point LLAMA at the pinned llama.cpp checkout}"
test "$(git -C "$LLAMA" rev-parse HEAD)" = ce045362e1b7d8ee0302c3f39da47a4e481c9e09
git -C "$LLAMA" diff --quiet HEAD -- src ggml include || exit 2
cmake -S "$LLAMA" -B build/bmetal -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path \
    -DGGML_NATIVE=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_ACCELERATE=ON -DGGML_BLAS=ON \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
cmake --build build/bmetal --target llama -j 7
mkdir -p build/stockmetal
cp -L build/bmetal/bin/*.1.dylib build/stockmetal/
cp build/stock/screen.dylib build/stockmetal/
sed -e 's/mp.n_gpu_layers=0/mp.n_gpu_layers=99/' -e 's/p.offload_kqv=false;p.op_offload=false/p.offload_kqv=true;p.op_offload=true/' src/bridge.cpp >build/metalbridge.cpp
cat >>build/metalbridge.cpp <<'EOF'
#include "ggml-backend.h"
extern "C" const char *yds_device(Engine *e){
    auto t=e->model->get_tensor("blk.0.attn_q.weight");
    return t&&t->buffer?ggml_backend_buffer_name(t->buffer):"unavailable";
}
EOF
clang++ -O3 -std=c++20 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -dynamiclib -I"$LLAMA/src" -I"$LLAMA/include" -I"$LLAMA/ggml/include" build/metalbridge.cpp -Lbuild/bmetal/bin -lllama -lggml-base -lggml-cpu -Wl,-rpath,@loader_path -o build/stockmetal/bridge.dylib
