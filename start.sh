#!/bin/bash

# Quick start script for YOLO Pose + Fluid Simulation

echo "======================================"
echo "YOLO Pose + Fluid Simulation"
echo "======================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies if needed
if [ ! -f "venv/.installed" ]; then
    echo "Installing Python dependencies..."
    pip install -r backend/requirements.txt
    touch venv/.installed
fi

echo ""
echo "Starting backend server..."
echo "Press Ctrl+C to stop"
echo ""
echo "After the server starts, open another terminal and run:"
echo "  python3 -m http.server 8000"
echo "Then open: http://localhost:8000/frontend/"
echo ""

cd backend
python server.py
