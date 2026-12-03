#!/usr/bin/env bash
# Switch Hotspot → Wi‑Fi, git pull, then back to Hotspot.
# Prefer: ./safe_pull.sh  (handles sudo + nohup)
# Usage:
#   ./pull_via_wifi.sh
#   ./pull_via_wifi.sh --ssid netplan-wlan0-Cumpstone
#   ./pull_via_wifi.sh -s "My Other Wifi"

set -euo pipefail
trap '' HUP
trap '[[ -n "${SUDO_KEEP_PID:-}" ]] && kill "$SUDO_KEEP_PID" 2>/dev/null || true' EXIT

HOTSPOT_CONN="${HOTSPOT_CONN:-Hotspot}"
REPO_DIR="${REPO_DIR:-$HOME/ugv}"
SSID="netplan-wlan0-Cumpstone"
LOG="${LOG:-/tmp/ugv-pull.log}"
WAIT_SEC="${WAIT_SEC:-15}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--ssid)
      SSID="${2:?--ssid needs a value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--ssid SSID]"
      echo "  Default SSID: netplan-wlan0-Cumpstone"
      exit 0
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

exec >>"$LOG" 2>&1
echo "===== $(date) ssid=$SSID ====="

sudo nmcli connection down "$HOTSPOT_CONN" || true
sudo nmcli connection up "$SSID"
sleep "$WAIT_SEC"

cd "$REPO_DIR"
git pull || echo "git pull failed"

sudo nmcli connection down "$SSID" || true
sudo nmcli connection up "$HOTSPOT_CONN"

echo "===== done $(date) ====="
[[ -n "${SUDO_KEEP_PID:-}" ]] && kill "$SUDO_KEEP_PID" 2>/dev/null || true
