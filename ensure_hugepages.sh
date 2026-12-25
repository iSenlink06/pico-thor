#!/usr/bin/env bash
# Pre-start boot guard for pico-thor services (runs as root via ExecStartPre=+)
#   1) Enforces a safe HugePages ceiling on 64 GB Thor (MemTotal ~58.67 GiB) so the PREEMPT_RT
#      Linux kernel never runs out of 4KB host RAM (pico-muse ~6.3G RSS, pico-qwen4 ~9.4G RSS).
#   2) Warns if host Swap < 8 GiB and clamps HugePages automatically when Swap is missing.
#   3) Keeps volatile /run/log/journal bounded on embedded rootfs.
#   4) Masks embedded-OS storage quota auto-cleaner units (*partition*manager*.service).
set -euo pipefail

TARGET="${PICO_HUGEPAGES:-21760}"
HP_FILE="/proc/sys/vm/nr_hugepages"

MEM_TOTAL_KIB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
SWAP_TOTAL_KIB=$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)

# Reserve normal 4KB RAM for OS + C++ RSS + page cache to prevent RT-kernel hard freeze:
# - With >= 8 GiB Swap: keep >= 10.5 GiB (10752 MiB) 4KB RAM -> max ~24665 pages on 58.67 GiB Thor
# - With <  8 GiB Swap: keep >= 12.5 GiB (12800 MiB) 4KB RAM -> max ~23641 pages on 58.67 GiB Thor
if [[ "${SWAP_TOTAL_KIB:-0}" -lt 8388608 ]]; then
    echo "[pico-thor-guard] WARNING: SwapTotal=$((SWAP_TOTAL_KIB / 1024)) MiB (< 8 GiB)." >&2
    echo "[pico-thor-guard] WARNING: 64GB Thor Linux only sees ~58.67 GiB; recommend 16 GiB swapfile to prevent OOM/RT freeze." >&2
    MIN_HOST_MIB=12800
else
    MIN_HOST_MIB=10752
fi

if [[ "${MEM_TOTAL_KIB:-0}" -gt 0 && "${PICO_ALLOW_UNSAFE_HUGEPAGES:-0}" != "1" ]]; then
    MEM_TOTAL_MIB=$((MEM_TOTAL_KIB / 1024))
    MAX_SAFE_HP=$(( (MEM_TOTAL_MIB - MIN_HOST_MIB) / 2 ))
    if [[ "$MAX_SAFE_HP" -gt 0 && "$TARGET" -gt "$MAX_SAFE_HP" ]]; then
        echo "[pico-thor-guard] Clamping PICO_HUGEPAGES=$TARGET -> $MAX_SAFE_HP (reserving ${MIN_HOST_MIB} MiB 4KB host RAM; Swap=$((SWAP_TOTAL_KIB / 1024)) MiB)" >&2
        TARGET="$MAX_SAFE_HP"
    fi
fi

if [[ -r "$HP_FILE" ]]; then
    CUR="$(cat "$HP_FILE")"
    if [[ "$CUR" -ne "$TARGET" ]]; then
        echo "[pico-thor-guard] vm.nr_hugepages=$CUR != $TARGET, adjusting..."
        echo "$TARGET" > "$HP_FILE"
        CUR="$(cat "$HP_FILE")"
        if [[ "$CUR" -lt "$TARGET" ]]; then
            sync
            echo 3 > /proc/sys/vm/drop_caches
            echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
            echo "$TARGET" > "$HP_FILE"
            CUR="$(cat "$HP_FILE")"
        fi
        echo "[pico-thor-guard] vm.nr_hugepages now $CUR (target $TARGET)"
    fi
fi

# Keep volatile /run/log/journal bounded on embedded rootfs
if [[ -d /run/log/journal ]]; then
    read -r JKB _ < <(du -sk /run/log/journal 2>/dev/null || echo "0")
    if [[ -n "${JKB:-}" && "$JKB" -gt 81920 ]]; then
        echo "[pico-thor-guard] /run/log/journal=${JKB}KiB > 80MiB, vacuuming to 64M"
        journalctl --vacuum-size=64M >/dev/null 2>&1 || true
    fi
fi

# Guard against embedded-OS partition-quota auto-cleaner daemons that delete unrecognised
# directories on data partitions once usage crosses ~50%. Set PICO_SKIP_PARTITION_GUARD=1 to skip.
if [[ "${PICO_SKIP_PARTITION_GUARD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
    while IFS= read -r _unit; do
        [[ -z "$_unit" ]] && continue
        _state="$(systemctl is-enabled "$_unit" 2>/dev/null || true)"
        _active="$(systemctl is-active "$_unit" 2>/dev/null || true)"
        if [[ "$_state" != "masked" || "$_active" == "active" || "$_active" == "activating" ]]; then
            echo "[pico-thor-guard] Stopping & masking storage quota auto-cleaner '$_unit' to protect model weights"
            systemctl stop "$_unit" 2>/dev/null || true
            systemctl mask "$_unit" 2>/dev/null || true
        fi
    done < <(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}')
fi
