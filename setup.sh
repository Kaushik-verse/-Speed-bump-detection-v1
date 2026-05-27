#!/usr/bin/env bash
# setup.sh — One-command local setup for Speed Bump Detection
# Usage:  bash setup.sh
# Tested: macOS (Python 3.9+)

set -e
BOLD="\033[1m"
GREEN="\033[32m"
YELLOW="\033[33m"
RED="\033[31m"
RESET="\033[0m"

echo -e "${BOLD}╔══════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}║   Speed Bump Detection — Setup Script    ║${RESET}"
echo -e "${BOLD}╚══════════════════════════════════════════╝${RESET}"
echo ""

# ── Python version check ──────────────────────────────────────────────────────
PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
    echo -e "${RED}ERROR: Python not found. Install Python 3.9+ from python.org${RESET}"
    exit 1
fi

PY_VERSION=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo -e "${GREEN}✓ Python $PY_VERSION found at $PYTHON${RESET}"

# ── Create directories ────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Creating project directories...${RESET}"
mkdir -p models data
echo -e "${GREEN}✓ models/ and data/ ready${RESET}"

# ── Virtual environment (optional but recommended) ────────────────────────────
if [ ! -d ".venv" ]; then
    echo ""
    echo -e "${BOLD}Creating virtual environment in .venv/ ...${RESET}"
    $PYTHON -m venv .venv
    echo -e "${GREEN}✓ Virtual environment created${RESET}"
fi

# ── Activate venv ─────────────────────────────────────────────────────────────
source .venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${RESET}"

# ── Install dependencies ──────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Installing dependencies from requirements.txt ...${RESET}"
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo -e "${GREEN}✓ All dependencies installed${RESET}"

# ── Check for model file ──────────────────────────────────────────────────────
echo ""
if [ -f "models/best.pt" ]; then
    SIZE=$(du -sh models/best.pt | cut -f1)
    echo -e "${GREEN}✓ models/best.pt found ($SIZE)${RESET}"
else
    echo -e "${YELLOW}⚠  models/best.pt not found${RESET}"
    echo -e "   To get the model:"
    echo -e "   1. Open train_colab.ipynb in Google Colab"
    echo -e "   2. Set Runtime → T4 GPU"
    echo -e "   3. Get a free API key at roboflow.com"
    echo -e "   4. Run all cells → last cell downloads best.pt"
    echo -e "   5. Move it here:  mv ~/Downloads/best.pt models/best.pt"
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}╔══════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}║             Setup Complete!              ║${RESET}"
echo -e "${BOLD}╚══════════════════════════════════════════╝${RESET}"
echo ""
echo -e "  ${BOLD}Launch the app:${RESET}"
echo -e "    source .venv/bin/activate"
echo -e "    streamlit run app.py"
echo ""
echo -e "  ${BOLD}Process a video:${RESET}"
echo -e "    python src/video_processor.py --input road.mp4 --output out.mp4"
echo ""
