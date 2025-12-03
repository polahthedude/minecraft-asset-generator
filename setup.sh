#!/bin/bash

echo "========================================"
echo "Minecraft Asset Generator - Setup Script"
echo "========================================"
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed."
    echo "Please install Python 3.10+ first."
    exit 1
fi

echo "[1/4] Creating virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "Virtual environment created."
else
    echo "Virtual environment already exists."
fi

echo
echo "[2/4] Activating virtual environment..."
source .venv/bin/activate

echo
echo "[3/4] Upgrading pip..."
python -m pip install --upgrade pip

echo
echo "[4/4] Installing dependencies..."
pip install -r requirements.txt

echo
echo "========================================"
echo "Setup complete!"
echo "========================================"
echo
echo "To run the application:"
echo "  1. Activate the environment: source .venv/bin/activate"
echo "  2. Run the app: python src/app.py"
echo
echo "Or simply run: ./run.sh"
echo
