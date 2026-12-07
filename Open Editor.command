#!/bin/sh
# Double-click: opens the Character Forge editor in your browser.
# Keep this window open while you use the editor (it runs the builds). Close it to stop.
cd "$(dirname "$0")"
if ! python3 -c "import numpy, PIL" 2>/dev/null; then
  echo "Installing the Python helpers the builder needs (numpy, pillow, matplotlib)..."
  python3 -m pip install --user numpy pillow matplotlib || { echo "Could not install. Ask Claude for help."; read -r _; exit 1; }
fi
if [ ! -d node_modules ]; then
  echo "First run: installing (one time, about a minute)..."
  npm install || { echo "npm install failed."; read -r _; exit 1; }
fi
npm run editor
