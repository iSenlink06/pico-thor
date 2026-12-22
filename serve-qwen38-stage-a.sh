#!/usr/bin/env bash
# Dual-Thor PP=2 Stage A Worker (layers [0..24) + 53.72 GB Layer-1 PLE n-gram table)
set -euo pipefail
ulimit -c 0

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -d "$ROOT_DIR/cuda13/rt/bin" ]]; then
    export PATH="$ROOT_DIR/cuda13/rt/bin:$PATH"
fi
CUDA13_LD=""
for _d in "$ROOT_DIR/cuda13/cublas/lib" "$ROOT_DIR/cuda13/compat" "$ROOT_DIR/cuda13/rt/lib"; do
    if [[ -d "$_d" ]]; then
        CUDA13_LD="${CUDA13_LD:+$CUDA13_LD:}$_d"
    fi
done
if [[ -n "$CUDA13_LD" ]]; then
    export LD_LIBRARY_PATH="${CUDA13_LD}:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${PICO_EXTRA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

BIN="${PICO_BIN:-$ROOT_DIR/build/pico-qwen38}"
MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen3.8-Flash-Next-NVFP4-stage-a}"
PP_BIND_HOST="${PICO_PP_HOST:-0.0.0.0}"
PP_PORT="${PICO_PP_PORT:-39680}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-bf16}"
KV_DTYPE="${PICO_KV_DTYPE:-bf16}"
MAX_SLOTS="${PICO_MAX_SLOTS:-2}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-131072}"
export PICO_PLE_CACHE_MB="${PICO_PLE_CACHE_MB:-3584}"

exec "$BIN" \
    --model "$MODEL_DIR" \
    --stage a \
    --pp-host "$PP_BIND_HOST" \
    --pp-port "$PP_PORT" \
    --dense-dtype "$DENSE_DTYPE" \
    --kv-dtype "$KV_DTYPE" \
    --no-dflash \
    --no-vision \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT"
