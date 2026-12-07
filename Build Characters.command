#!/bin/sh
# Double-click: builds every recipe in recipes/ into characters/ (with preview pictures).
cd "$(dirname "$0")"
if ! python3 -c "import numpy, PIL" 2>/dev/null; then
  echo "Installing the Python helpers this needs (numpy, pillow, matplotlib)..."
  python3 -m pip install --user numpy pillow matplotlib || { echo "Could not install. Ask Claude for help."; read -r _; exit 1; }
fi
if [ ! -d node_modules ] && command -v npm >/dev/null; then
  echo "First run: installing the compressor (one time)..."
  npm install || echo "npm install failed: characters will be built without compression."
fi
python3 builder/forge.py --preview "$@"
echo
echo "Done. Your characters are in the characters folder."
read -r -p "Press Return to close." _
