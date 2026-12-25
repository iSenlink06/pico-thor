# Release Notes — `pico-thor v0.12.0-opt` (Blackwell `sm_110a`)

## Highlights (`pico-qwen4` & `pico-muse`)

1. **Unified 64-Token `PagedKvPool` + 128-Token Radix Prefix Tree + Morris 8-bit LFU (`pico-qwen4`)**:
   - Scales `Qwen4-35B-A3B-NVFP4` on 64 GB DRIVE/Jetson Thor from `2×524K` to **`8×524K FP8 KV`** (`PagedKvPool 14.80 GiB / 1416K physical KV tokens` + `2.00 GiB` L2 Compact RAM prefix cache) with `GPU free = 2.62 / 46.00 GiB`.
   - Tested on Thor `sm_110a` at `C=8` full-slot concurrency: **`275–278 tok/s`** aggregate throughput (0 failures).
2. **`EqSpec` + `GlobalSpecMem` Cross-Request 4-Gram Cache**:
   - Dynamically shrinks draft tree width under multi-slot batching (`C=4` heterogeneous concurrency `+2.9%` on Thor).
3. **Zero-Writeback Argmax LM Head + `M=1` `L2::cs` Hint + Ping-Pong HTTP Overlap**:
   - `PICO_CERT_LMHEAD` defaults to `0` (opt-in via env) after silicon validation on Qwen4-35B; saves `276 MiB` VRAM while preserving bit-exact parity.
4. **New Endpoints, Version Reporting & Compile-Time Zero-Spill Gate**:
   - Added `POST /v1/nll` (exact FP32 token NLL & PPL evaluation).
   - Updated runtime version reporting (`"0.12.0-opt"`) across both `pico-qwen4` (`/api/extra/version`) and `pico-muse` (`/health`).
   - `build_thor.sh` enforces `cuobjdump --dump-resource-usage` `[0-spill]` across all `pico-qwen4` and `pico-muse` kernels.
   - `pico-muse` restricts `L2::evict_first` to large Target projections (`>=32M`), keeping `DFlash-2` L2-hot.

## Recommended `8×524K` Production Parameters (`pico-qwen4`)

```bash
PICO_MAX_SLOTS=8
PICO_MAX_CONTEXT=524288
PICO_KV_RAM_CACHE_GB=2
PICO_EQSPEC=1
PICO_DENSE_DTYPE=fp8
PICO_KV_DTYPE=fp8
PICO_HUGEPAGES=23552
PICO_HC4_L2_PIN=0
```

> **Host RAM & Swap Note (64 GB Thor)**: Linux sees `~58.67 GiB` total RAM; `pico-qwen4` (`8x524K` + `2G` L2) uses `~8.4–9.4 GiB` 4KB host RSS and `pico-muse` (`1M BF16`) uses `~6.1–6.3 GiB` 4KB host RSS. Ensure **`>= 12–16 GiB` Swap** is enabled and do not exceed `PICO_HUGEPAGES=23552` (`46.00 GiB`) on headless/RT-kernel nodes without Swap.
