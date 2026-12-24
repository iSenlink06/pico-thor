#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

CU135="${CU135:-$SCRIPT_DIR/cuda13}"
if [[ -x "${CU135}/toolchain/x86_64-nvcc135u1/bin/nvcc" ]]; then
    NVCC_BIN="${CU135}/toolchain/x86_64-nvcc135u1/bin/nvcc"
    CUOBJ="${CU135}/toolchain/x86_64-nvcc135u1/bin/cuobjdump"
    NVCC_CMD="${NVCC_BIN} --cudart=shared -I${CU135}/include"
    EXTRA_LIB_FLAGS="-L${CU135}/runtime/aarch64 -L${CU135}/compat/aarch64 -Xlinker --allow-shlib-undefined"
    CXX_CMD="${CXX:-aarch64-linux-gnu-g++}"
else
    NVCC_CMD="${NVCC:-nvcc}"
    CUOBJ="${CUOBJDUMP:-cuobjdump}"
    EXTRA_LIB_FLAGS="${EXTRA_LIB:-}"
    CXX_CMD="${CXX:-g++}"
fi

make clean
make -j"$(nproc)" all \
    NVCC="${NVCC_CMD}" \
    CXX="${CXX_CMD}" \
    LINEINFO="-lineinfo" \
    EXTRA_LIB="${EXTRA_LIB_FLAGS}"

file build/pico-qwen4 build/pico-muse
sha256sum build/pico-qwen4 build/pico-muse

for bin in build/pico-qwen4 build/pico-muse; do
    BAD=$("${CUOBJ}" --dump-resource-usage "${bin}" | grep -B1 -E 'LOCAL:[1-9]' || true)
    if [ -n "${BAD}" ]; then
        echo "ERROR: non-zero stack/local spill detected in ${bin}:"
        echo "${BAD}"
        exit 1
    fi
    echo "[0-spill] ${bin}: PASS (LOCAL:0 spill-free across all kernels)"
done
