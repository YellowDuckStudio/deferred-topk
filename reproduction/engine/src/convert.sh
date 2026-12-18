#!/bin/sh
set -eu
: "${LLAMA:?Point LLAMA to the pinned llama.cpp checkout}"
: "${PY:=python3}"
case "$1" in
  gemma) name=target; folder=model ;;
  *) echo 'Use gemma.' >&2; exit 2 ;;
esac
mkdir -p cache results logs
"$PY" src/download.py "$1" --local
formats="bf16 f32"
if [ "${2:-}" = "--minimal" ]; then formats=bf16; fi
for f in $formats; do
    if ! test -s "cache/$name-$f.gguf"; then
        "$PY" "$LLAMA/convert_hf_to_gguf.py" "$folder" --outtype "$f" --outfile "cache/$name-$f.pending.gguf"
        mv "cache/$name-$f.pending.gguf" "cache/$name-$f.gguf"
    fi
done
