#!/bin/bash

# Kill background processes on exit
trap "trap - SIGTERM && kill -- -$$" SIGINT SIGTERM EXIT

echo "Starting GaussianFace Demo..."

# Start Backend
# Start Backend
echo "Starting Backend (Port 9001)..."
# No cd, run from root to support absolute imports `demo.backend`
# Check if uvicorn is installed in the current environment or default
if command -v uvicorn &> /dev/null; then
    uvicorn demo.backend.main:app --host 0.0.0.0 --port 9001 &
else
    # Try using python -m uvicorn
    python3 -m uvicorn demo.backend.main:app --host 0.0.0.0 --port 9001 &
fi
BACKEND_PID=$!

# Wait for backend to be ready (optional but good)
sleep 2

# Start Frontend
echo "Starting Frontend..."
cd demo/frontend
npm run dev -- --host &
FRONTEND_PID=$!
cd ../../

echo "Demo is running!"
echo "Backend: http://localhost:9001"
echo "Frontend: http://localhost:5173 (usually)"
echo "Press Ctrl+C to stop."

wait
