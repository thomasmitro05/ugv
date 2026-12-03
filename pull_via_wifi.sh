#!/usr/bin/env bash
# Switch Hotspot → Wi‑Fi, git pull, then back to Hotspot.
# Prefer: ./safe_pull.sh  (handles sudo + nohup)
# Usage:
#   ./pull_via_wifi.sh
#   ./pull_via_wifi.sh --ssid BobcatNet
#   ./pull_via_wifi.sh -s "My Other Wifi"

# No `set -e`: any failure must still fall through to restoring the Hotspot.
set -uo pipefail
trap '' HUP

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

restore() {
  sudo nmcli connection down "$SSID" 2>/dev/null || true
  for _ in 1 2 3; do
    sudo nmcli connection up "$HOTSPOT_CONN" && break
    echo "hotspot failed to come up, retrying…"
    sleep 5
  done
  [[ -n "${SUDO_KEEP_PID:-}" ]] && kill "$SUDO_KEEP_PID" 2>/dev/null || true
  echo "===== done $(date) ====="
}
trap restore EXIT

sudo nmcli connection down "$HOTSPOT_CONN" || true
if sudo nmcli connection up "$SSID"; then
  sleep "$WAIT_SEC"
  git -C "$REPO_DIR" pull || echo "git pull failed"
else
  echo "could not join '$SSID' — not in range? use --ssid <name>"
fi
