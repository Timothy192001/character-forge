#!/bin/sh
# Double-click: makes the game's character file V68.glb from your Athlete V68 .blend file.
# Your .blend file is only read, never changed.
case $1 in ""|/*) FILE=$1 ;; *) FILE=$PWD/$1 ;; esac
cd "$(dirname "$0")/.." || exit 2
stop() { echo; echo "$1"; echo "Press Return to close."; read -r _; exit 2; }

APP=
for X in "$BLENDER" "$(command -v blender)" /Applications/Blender*.app/Contents/MacOS/Blender "$HOME"/Applications/Blender*.app/Contents/MacOS/Blender; do
  [ -f "$X" ] && [ -x "$X" ] || continue
  V=$("$X" --version 2>/dev/null | sed -n 's/^Blender //p' | head -n 1)
  [ -n "$APP" ] || { APP=$X; VERSION=$V; }
  case $V in 4.3*) APP=$X; VERSION=$V; break ;; esac
done
[ -n "$APP" ] || stop "Blender was not found. Put Blender 4.3.2 into the Applications folder and try again."
case $VERSION in 4.3*) ;; *) echo "Note: this was made for Blender 4.3.2, but found $VERSION. It may not work." ;; esac

if [ -z "$FILE" ]; then
  echo "Drag your Athlete V68 .blend file (with the robe on) into this window and press Return."
  echo "Or press only Return to make the test character again."
  read FILE      # without -r: the window writes a space in a dragged name as "\ "
  case $FILE in \"*\"|\'*\') FILE=${FILE#?}; FILE=${FILE%?} ;; esac
fi
case $FILE in ""|*.blend) ;; *) stop "This is not a .blend file: $FILE" ;; esac
[ -z "$FILE" ] || [ -f "$FILE" ] || stop "There is no such file: $FILE"

if [ -n "$FILE" ]; then
  NAME=V68
  set -- "$FILE" --python-exit-code 2 -P game_ready/export_game_glb.py --
else
  NAME=V68-preview
  set -- --factory-startup --python-exit-code 2 -P game_ready/export_game_glb.py -- --standin
fi
OUT=game_ready/$NAME.glb
LOG=game_ready/log.txt
echo
echo "Working. This takes about five minutes."
{ "$APP" -b "$@" --out "$OUT" 2>&1; echo $? > "$LOG.code"; } | tee "$LOG" | grep --line-buffered -E '^(\[(game|look)\]|Moves|ERROR|The rig| +- |[0-9]+ clips)'
CODE=$(cat "$LOG.code"); rm -f "$LOG.code"
[ "$CODE" = 0 ] || stop "It could not finish. Everything it said is in $LOG"

if command -v node >/dev/null; then
  echo
  node game_ready/check_in_game.mjs "$OUT"
  [ $? != 1 ] || stop "The game would not take this file. The lines above say why."
fi
echo
echo "Done: $PWD/$OUT"
echo "Copy it into the game's folder public/models/ and open the game with ?v68 at the end of its address."
[ "$NAME" = V68 ] && echo "Keep it private: the game's repository and this one are public, so do not commit V68.glb to them."
if command -v open >/dev/null; then open -R "$OUT"; fi
exit 0
