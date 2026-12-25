# Release Notes — `pico-thor v0.12.0-opt` (Blackwell `sm_110a`)

## Highlights & Measured Improvements (`pico-qwen4` & `pico-muse`)

| Engine / Feature | Implementation | Thor `sm_110a` Measured Result |
| :--- | :--- | :--- |
| **`pico-qwen4` `8×524K FP8 KV`** | Unified `64-Token PagedKvPool` + `128-Token Radix` + Morris 8-bit LFU + `2.00 GiB` L2 RAM cache | `14.80 GiB / 1416K` physical KV tok, `GPU free = 2.62 / 46.00 GiB`, **`C=8` `275–278 tok/s`** (`0` failures) |
| **`EqSpec` + `GlobalSpecMem`** | Adaptive multi-slot draft block width + lock-free 4-gram cross-request suffix cache | `C=4` heterogeneous concurrency **`+2.9%`** (`247.26 → 254.52 tok/s`) |
| **Argmax LM Head & `L2::cs` Hint** | `PICO_CERT_LMHEAD=0` default (opt-in) + Ping-Pong HTTP overlap | Saves `276 MiB` VRAM with bit-exact parity |
| **`pico-muse` `L2::evict_first` Scoping** | Restricts `L2::evict_first` to large Target projections (`>=32M`), keeps `DFlash-2` L2-hot | Preserves speculative draft speed under `1M BF16` load |
| **New Endpoints & Spill Gate** | `POST /v1/nll` (FP32 NLL/PPL), `"0.12.0-opt"` version string, `build_thor.sh` `cuobjdump` `[0-spill]` | Both `pico-qwen4` & `pico-muse` pass `[0-spill]` |

## Recommended `8×524K` Production Parameters (`pico-qwen4`)

| Environment Variable | Value | Purpose |
| :--- | :---: | :--- |
| `PICO_MAX_SLOTS` | `8` | 8 concurrent request slots |
| `PICO_MAX_CONTEXT` | `524288` | 512K context per slot (`FP8 KV`) |
| `PICO_KV_RAM_CACHE_GB` | `2` | 2 GiB L2 compact host RAM prefix cache |
| `PICO_EQSPEC` | `1` | Enable dynamic speculative tree sizing |
| `PICO_DENSE_DTYPE` | `fp8` | FP8 dense weights |
| `PICO_KV_DTYPE` | `fp8` | FP8 Full-KV cache |
| `PICO_HUGEPAGES` | `23552` | `46.00 GiB` safe HugePages cap on 64 GB Thor |
| `PICO_HC4_L2_PIN` | `0` | Leave L2 pinning disabled for balanced throughput |

## 64 GB Thor Host RAM & Swap Guardrails

| Item | Safe Threshold | Notes |
| :--- | :---: | :--- |
| **OS Total RAM (`MemTotal`)** | `~58.67 GiB` | Unified memory shared between Linux 4KB pages and 2MB GPU HugePages |
| **`pico-qwen4` (`8×524K + 2G L2`) 4KB RSS** | `~8.4–9.4 GiB` | Requires Swap or conservative `PICO_HUGEPAGES` |
| **`pico-muse` (`1M BF16`) 4KB RSS** | `~6.1–6.3 GiB` | Requires Swap when `PICO_HUGEPAGES` approaches `23552` |
| **Required Swap (`/swapfile`)** | **`>= 12–16 GiB`** | Mandatory before production serving; do not exceed `PICO_HUGEPAGES=23552` (`46.00 GiB`) |
