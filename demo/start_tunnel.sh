#!/bin/bash

echo "Starting Cloudflare Tunnels..."

# Check if cloudflared is installed
if ! command -v cloudflared &> /dev/null; then
    echo "Error: cloudflared is not installed or not in PATH."
    echo "Please install it from: https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/install-and-setup/installation/"
    exit 1
fi

# Tunnel for Frontend (assuming port 5173)
echo "Exposing Frontend (Port 5173)..."
cloudflared tunnel --url http://localhost:5173 > frontend_tunnel.log 2>&1 &
FRONTEND_PID=$!

# Tunnel for Backend (assuming port 9001)
echo "Exposing Backend (Port 9001)..."
cloudflared tunnel --url http://localhost:9001 > backend_tunnel.log 2>&1 &
BACKEND_PID=$!

echo "Tunnels started. Check logs for URLs:"
echo "Frontend: tail -f frontend_tunnel.log"
echo "Backend:  tail -f backend_tunnel.log"
echo "Press Ctrl+C to stop."

wait
