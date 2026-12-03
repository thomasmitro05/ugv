#!/usr/bin/env bash
# One command from hotspot SSH: cache sudo, background pull, then rejoin ugv-pi.
# Usage:  ./safe_pull.sh
#         ./safe_pull.sh --ssid BobcatNet      (default: netplan-wlan0-Cumpstone)
set -euo pipefail
cd "$(dirname "$0")"
chmod +x pull_via_wifi.sh 2>/dev/null || true

echo "Enter sudo password if asked (needed for nmcli)…"
sudo -v

# Keep sudo alive while the background job may still need nmcli
( while true; do sudo -n true 2>/dev/null || exit; sleep 30; done ) &
SUDO_KEEP=$!

nohup env SUDO_KEEP_PID="$SUDO_KEEP" ./pull_via_wifi.sh "$@" >/dev/null 2>&1 &
disown

echo "Pull running in background (log: /tmp/ugv-pull.log)."
echo "SSH will drop when Hotspot goes down — that's normal."
echo "Rejoin Wi‑Fi 'ugv-pi', wait ~30–45s, then:"
echo "  cat /tmp/ugv-pull.log && git -C ~/ugv log -1 --oneline"
