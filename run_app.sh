#!/bin/bash
# run_app.sh — Launch the Movie Recommendation Web App
# Double-click this file or run it in Terminal

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"
STREAMLIT="$SCRIPT_DIR/.venv/bin/streamlit"

echo "============================================"
echo "  🎬 Movie Recommendation System"
echo "  Starting web app..."
echo "============================================"
echo ""

# Check venv exists
if [ ! -f "$VENV_PYTHON" ]; then
    echo "❌ Virtual environment not found at .venv/"
    echo "   Please run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt streamlit"
    exit 1
fi

echo "✅ Virtual environment found."
echo "🚀 Launching app at http://localhost:8501"
echo "   (Your browser should open automatically)"
echo "   Press Ctrl+C to stop the server."
echo ""

cd "$SCRIPT_DIR"
"$STREAMLIT" run app.py --server.port 8501 --server.headless false
