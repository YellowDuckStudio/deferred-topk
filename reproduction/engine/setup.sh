#!/bin/sh
# Build the Apple silicon decoder and prepare Gemma's local weights and index.
set -eu
cd "$(dirname "$0")"
: "${LLAMA:?Set LLAMA to the absolute path of the pinned llama.cpp checkout}"
export PY="${PY:-python3}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 KMP_BLOCKTIME=0 HF_HUB_DISABLE_TELEMETRY=1
unset YDS_BACKEND
mkdir -p build logs results cache
build_engine() {
    sh src/build.sh
    "$PY" src/move.py
    sh src/metal.sh
}
prepare_model() {
    "$PY" src/download.py gemma
    sh src/convert.sh gemma
    "$PY" -c 'import sys; sys.path.insert(0, "src"); from corpus import data; data("test")'
    "$PY" src/corpus.py gemma
    "$PY" src/prepare.py --seed-only gemma
}
case "${1:-all}" in
    build) build_engine ;;
    prepare) prepare_model ;;
    all) build_engine; prepare_model ;;
    *) printf 'Usage: sh setup.sh [build|prepare|all]\n' >&2; exit 2 ;;
esac
