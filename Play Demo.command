#!/bin/sh
# Double-click: opens the playground in your browser (installs its parts the first time).
cd "$(dirname "$0")"
if [ ! -d node_modules ]; then
  echo "First run: installing (one time, about a minute)..."
  npm install || { echo "npm install failed."; read -r _; exit 1; }
fi
npm run demo
