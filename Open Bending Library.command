#!/bin/sh
# Double-click: opens the bending library in your browser: five fighters, 100 moves, frame by frame.
# Keep this window open while you look around. Close it to stop.
cd "$(dirname "$0")" || exit 1
if [ ! -d node_modules ]; then
  echo "First run: installing (one time, about a minute)..."
  npm install || { echo "npm install failed."; read -r _; exit 1; }
fi
npm run bending
