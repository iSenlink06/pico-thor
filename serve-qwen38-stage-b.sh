#!/usr/bin/env bash
# Dual-Thor PP=2 Stage B Master & HTTP Server (layers [24..48) + lm_head + Qwen3.8-Flash-Next-DFlash2)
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
MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen3.8-Flash-Next-NVFP4-stage-b}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-$ROOT_DIR/models/Qwen3.8-Flash-Next-DFlash2}"
STAGE_A_HOST="${PICO_PP_HOST:?Set PICO_PP_HOST to Stage A IPv4 address}"
PP_PORT="${PICO_PP_PORT:-39680}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-bf16}"
KV_DTYPE="${PICO_KV_DTYPE:-bf16}"
MAX_SLOTS="${PICO_MAX_SLOTS:-2}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-131072}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"
ALIAS="${PICO_ALIAS:-qwen3.8-flash-next}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"

OPT_ARGS=()
if [[ -d "$DFLASH2_DIR" ]]; then
    OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
fi
if [[ -n "${PICO_API_KEY:-}" ]]; then
    OPT_ARGS+=(--api-key "$PICO_API_KEY")
fi

exec "$BIN" \
    --model "$MODEL_DIR" \
    "${OPT_ARGS[@]}" \
    --stage b \
    --pp-host "$STAGE_A_HOST" \
    --pp-port "$PP_PORT" \
    --dense-dtype "$DENSE_DTYPE" \
    --kv-dtype "$KV_DTYPE" \
    --no-vision \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --web-dir "$WEB_DIR"
