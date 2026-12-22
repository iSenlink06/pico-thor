#!/usr/bin/env bash
set -euo pipefail

# Host & NIC zero-copy tuning helper for Dual-Thor PP=2 (2.5GbE / 5GbE / 10GbE):
#   1) Raises Linux net.core.optmem_max to 4 MiB (+ 64 MiB socket rmem/wmem caps)
#      so Unified-Memory SO_ZEROCOPY / MSG_ZEROCOPY pins 32+ MiB activation frames with zc=1.
#   2) Disables Energy-Efficient Ethernet (EEE / LPI) on the inter-Thor NIC (critical on
#      USB 2.5GbE/5GbE r8152 & onboard Ethernet to eliminate 0.5-2 ms LPI wakeup stalls).

IFACE="${PICO_PP_IFACE:-}"
PEER="${PICO_PP_PEER:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --iface) IFACE="$2"; shift 2 ;;
        --peer)  PEER="$2"; shift 2 ;;
        -h|--help)
            cat <<EOF
Usage: sudo $(basename "$0") [--iface <ethX|enx...>] [--peer <STAGE1_OR_STAGE2_IP>]

Configures persistent Linux SO_ZEROCOPY socket limits (/etc/sysctl.d/99-pico-pp2-zerocopy.conf)
and disables Energy-Efficient Ethernet (EEE) on the inter-Thor NIC for Dual-Thor PP=2.
EOF
            exit 0
            ;;
        *) echo "[tune_pp2_network] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

run_root() {
    if [[ "$(id -u)" -eq 0 ]]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "[tune_pp2_network] ERROR: root or sudo required to apply sysctl/ethtool settings." >&2
        return 1
    fi
}

SYSCTL_FILE="/etc/sysctl.d/99-pico-pp2-zerocopy.conf"
run_root mkdir -p /etc/sysctl.d
run_root tee "$SYSCTL_FILE" >/dev/null <<'EOF'
# pico-thor Dual-Thor PP=2 Unified-Memory MSG_ZEROCOPY & TCP buffer limits
net.core.optmem_max = 4194304
net.core.rmem_max = 67108864
net.core.wmem_max = 67108864
EOF
run_root sysctl -p "$SYSCTL_FILE" >/dev/null 2>&1 || run_root sysctl -w net.core.optmem_max=4194304 >/dev/null

# Auto-detect the inter-Thor NIC if --iface was not explicitly supplied
if [[ -z "$IFACE" ]] && command -v ip >/dev/null 2>&1; then
    PEER_HOST="${PEER%%:*}"
    if [[ -n "$PEER_HOST" && "$PEER_HOST" != "127.0.0.1" && "$PEER_HOST" != "localhost" ]]; then
        IFACE="$(ip -o route get "$PEER_HOST" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
    fi
    if [[ -z "$IFACE" ]]; then
        IFACE="$(ip -o route show default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
    fi
fi

if [[ -n "$IFACE" && "$IFACE" != "lo" ]] && command -v ethtool >/dev/null 2>&1; then
    if run_root ethtool --set-eee "$IFACE" eee off 2>/dev/null; then
        echo "[tune_pp2_network] Disabled EEE on ${IFACE}."
    else
        echo "[tune_pp2_network] Note: ${IFACE} does not expose adjustable EEE (already off or unsupported)."
    fi
    SPEED="$(ethtool "$IFACE" 2>/dev/null | awk -F': ' '/Speed:/{print $2; exit}' || echo 'unknown')"
    echo "[tune_pp2_network] Ready: iface=${IFACE} speed=${SPEED} optmem_max=$(cat /proc/sys/net/core/optmem_max 2>/dev/null || echo 4194304)"
else
    echo "[tune_pp2_network] Ready: optmem_max=$(cat /proc/sys/net/core/optmem_max 2>/dev/null || echo 4194304)"
fi
