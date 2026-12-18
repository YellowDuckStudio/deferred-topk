#!/bin/sh
set -eu
: "${LLAMA:?Point LLAMA at the pinned llama.cpp checkout}"
test "$(git -C "$LLAMA" rev-parse HEAD)" = ce045362e1b7d8ee0302c3f39da47a4e481c9e09
clang++ -O3 -std=c++20 -mcpu=native -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    src/pure.cpp -Lbuild/bin -lllama -Wl,-rpath,@loader_path/bin -o build/quantize-pure
build/quantize-pure cache/target-bf16.gguf cache/target-pure.partial
mv cache/target-pure.partial cache/target-pure.gguf
if ! test -s cache/target-f16.gguf; then
    "$PY" "$LLAMA/convert_hf_to_gguf.py" model --outtype f16 --outfile cache/target-f16.pending.gguf
    mv cache/target-f16.pending.gguf cache/target-f16.gguf
fi
