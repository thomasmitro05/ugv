#!/usr/bin/env bash
# Start the Local-tier server. Join the Mac to the ugv-pi hotspot first.
cd "$(dirname "$0")/.."
[[ -x local_server/venv/bin/python ]] || { echo "Run ./local_server/setup_mac.sh first"; exit 1; }
exec local_server/venv/bin/python local_server/server.py "$@"
