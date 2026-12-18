#!/bin/sh
# Local Apple silicon reproduction. Keep generated weights outside the release.
set -eu
cd "$(dirname "$0")"
: "${PY:?Set PY to the absolute path of a native Python 3.11 interpreter}"
: "${WORK:?Set WORK to an absolute path for generated files}"
case "$WORK" in /*) ;; *) echo "WORK must be absolute" >&2; exit 2 ;; esac
case "$PY" in /*) ;; *) echo "PY must be absolute" >&2; exit 2 ;; esac
export PY WORK
YDS_RESOURCES="${YDS_RESOURCES:-}"
export YDS_BASE="$WORK/engine" YDS_DATA="$WORK/data"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
export VECLIB_MAXIMUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 KMP_BLOCKTIME=0
unset YDS_BACKEND YDS_CORPUS
prepare() {
    : "${LLAMA:?Point LLAMA at a clean checkout of the pinned revision}"
    export LLAMA
    if test -e "$YDS_BASE" || test -e "$YDS_DATA"; then
        echo "Choose a fresh WORK directory for setup" >&2
        exit 2
    fi
    mkdir -p "$WORK"
    cp -R engine "$YDS_BASE"
    if test -n "$YDS_RESOURCES"; then
        case "$YDS_RESOURCES" in /*) ;; *) echo "YDS_RESOURCES must be absolute" >&2; exit 2 ;; esac
        ln -s "$YDS_RESOURCES/gemma" "$YDS_BASE/model"
        "$PY" "$YDS_BASE/src/download.py" gemma --local
        mkdir -p "$YDS_DATA/transfer" "$YDS_DATA/diverse"
        for source in wiki.parquet mbpp.parquet; do
            cp "$YDS_RESOURCES/transfer/$source" "$YDS_DATA/transfer/"
        done
        for source in wiki.train.parquet code.train.parquet; do
            cp "$YDS_RESOURCES/diverse/$source" "$YDS_DATA/diverse/"
        done
        if test -d "$YDS_RESOURCES/guanaco"; then
            mkdir -p "$YDS_BASE/cache"
            for split in train eval; do
                doc="openassistant_best_replies_$split.jsonl"
                cp "$YDS_RESOURCES/guanaco/$doc" "$YDS_BASE/cache/"
            done
        fi
    fi
    sh "$YDS_BASE/setup.sh"
    "$PY" study/transfer.py download
    "$PY" study/domains.py download
    "$PY" study/domains.py check
    "$PY" study/calibrate.py
    "$PY" study/domains.py train
}
fit() {
    export HF_HUB_OFFLINE=1
    "$PY" study/fit.py gemma
    "$PY" study/certify.py gemma
    "$PY" study/build_draft.py
    mkdir -p "$YDS_DATA/sample"
    cp results/sample/reference.csv "$YDS_DATA/sample/reference.csv"
}
demo() {
    export HF_HUB_OFFLINE=1
    "$PY" study/decoder.py "At the edge of the forest" --tokens 24 --seed 42
}
reference() {
    export HF_HUB_OFFLINE=1
    "$PY" study/reference.py cpu
    cmp results/sample/reference.csv "$YDS_DATA/sample/reference.csv"
}
benchmark() {
    export HF_HUB_OFFLINE=1
    out="$WORK/measurements-$(date +%Y%m%d-%H%M%S)"
    "$PY" -u study/bench_series.py "$out"
    "$PY" compare.py "$out/timings.csv"
}
dense() {
    export HF_HUB_OFFLINE=1
    out="$WORK/dense-$(date +%Y%m%d-%H%M%S)"
    "$PY" -u study/bench_series.py "$out" dense
    "$PY" compare.py --study dense "$out/timings.csv"
}
stock() {
    : "${LLAMA:?Set LLAMA to the pinned llama.cpp checkout}"
    : "${MLXPY:?Set MLXPY to the separate MLX Python interpreter}"
    case "$MLXPY" in /*) ;; *) echo "MLXPY must be absolute" >&2; exit 2 ;; esac
    export LLAMA MLXPY HF_HUB_OFFLINE=1
    (
        cd "$YDS_BASE"
        sh src/stock_metal.sh
        sh src/pure.sh
    )
    out="$WORK/stock-$(date +%Y%m%d-%H%M%S)"
    "$PY" -u study/bench_stock.py "$out"
    "$PY" compare.py --study stock "$out/timings.csv"
}
case "${1:-all}" in
    prepare) prepare; fit ;;
    demo) demo ;;
    check) HF_HUB_OFFLINE=1 "$PY" study/check.py ;;
    reference) reference ;;
    benchmark) benchmark ;;
    dense) dense ;;
    stock) stock ;;
    all) prepare; fit; demo; benchmark; dense ;;
    *) echo "Usage: sh run.sh prepare|demo|check|reference|benchmark|dense|stock|all" >&2; exit 2 ;;
esac
