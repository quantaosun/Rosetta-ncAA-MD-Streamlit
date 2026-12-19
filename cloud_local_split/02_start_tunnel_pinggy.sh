#!/usr/bin/env bash
# Terminal 2 helper: expose the local compute worker (127.0.0.1:PORT) to
# Streamlit Community Cloud over HTTPS using Pinggy on SSH port 443.
#
# Usage:
#   bash cloud_local_split/02_start_tunnel_pinggy.sh [PORT] [--loop]
#
# Notes on 60-minute free Pinggy timeout:
#   * Free Pinggy tunnels expire after ~60 minutes and rotate to a new URL.
#   * Your local Terminal 1 worker (`compute_server.py`) keeps running your QM/MD
#     job untouched! Pass `--loop` to auto-reopen a fresh tunnel immediately, then
#     paste the new URL into the Streamlit sidebar to reconnect to the SAME job_id.
#   * For a permanent zero-timeout URL, use Tailscale Funnel (`tailscale funnel 8765`)
#     or a Named Cloudflare Tunnel (see cloud_local_split/guide/README.md).

set -euo pipefail

PORT="${1:-8765}"
LOOP_MODE="${2:-}"

echo "Checking local worker on http://127.0.0.1:${PORT}/health ..."
if ! curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "WARNING: Local worker did not respond on 127.0.0.1:${PORT}." >&2
    echo "Start Terminal 1 first:  bash cloud_local_split/01_start_worker.sh ${PORT}" >&2
fi

run_tunnel() {
    echo ""
    echo "Opening Pinggy SSH tunnel on port 443 -> 127.0.0.1:${PORT}"
    echo "(Press Enter if prompted for a password; verify the printed URL with:"
    echo "  curl -i https://<printed-url>/health  before pasting into Streamlit Cloud.)"
    echo ""
    ssh -p 443 \
        -o TCPKeepAlive=yes \
        -o ServerAliveInterval=25 \
        -o ServerAliveCountMax=3 \
        -R0:"127.0.0.1:${PORT}" a.pinggy.io
}

if [[ "${LOOP_MODE}" == "--loop" ]]; then
    while true; do
        run_tunnel || true
        echo ""
        echo "[tunnel] Session ended (e.g. 60-min free Pinggy limit). Reopening in 3s..."
        echo "[tunnel] Remember to paste the NEW https:// URL into the Streamlit sidebar to resume monitoring."
        sleep 3
    done
else
    exec ssh -p 443 \
        -o TCPKeepAlive=yes \
        -o ServerAliveInterval=25 \
        -o ServerAliveCountMax=3 \
        -R0:"127.0.0.1:${PORT}" a.pinggy.io
fi
