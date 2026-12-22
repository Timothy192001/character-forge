#!/bin/sh
# Double-click: tests the bending animations, films them, and opens the report and the video.
# Your .blend file is only read, never changed.
case $1 in ""|/*) FILE=$1 ;; *) FILE=$PWD/$1 ;; esac
cd "$(dirname "$0")/../.." || exit 2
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
  echo "Drag your Athlete V68 .blend file into this window and press Return."
  echo "Or press only Return to use the built-in test body."
  read FILE      # without -r: the window writes a space in a dragged name as "\ "
  case $FILE in \"*\"|\'*\') FILE=${FILE#?}; FILE=${FILE%?} ;; esac
fi
case $FILE in ""|*.blend) ;; *) stop "This is not a .blend file: $FILE" ;; esac
[ -z "$FILE" ] || [ -f "$FILE" ] || stop "There is no such file: $FILE"

if [ -n "$FILE" ]; then
  OUT="qa/bending_qa/results/$(basename "$FILE" .blend)"
  set -- "$FILE" -P qa/bending_qa/run_bending_qa.py --
else
  OUT=qa/bending_qa/results/test_body
  set -- --factory-startup -P qa/bending_qa/run_bending_qa.py -- --standin
fi
mkdir -p "$OUT" || stop "Could not make the folder $OUT"
echo
echo "Testing first, then filming. The filming takes about 15 minutes on a small computer."
{ "$APP" -b "$@" --out "$OUT" --video 2>&1; echo $? > "$OUT/exit_code"; } | tee "$OUT/log.txt" |
  grep --line-buffered -E '^ +(PASS|FAIL|rendered) |^ {10}[A-Z]|^(Body|Report|Showcase|ERROR)'
CODE=$(cat "$OUT/exit_code"); rm -f "$OUT/exit_code"

echo
case $CODE in
  0) echo "Everything passes." ;;
  1) echo "Some checks failed. The report says which, on which frame, and why." ;;
  *) stop "It could not finish. Everything it said is in $OUT/log.txt" ;;
esac
echo "The results are in $OUT"
if command -v open >/dev/null; then
  open -e "$OUT/report.md"
  open "$OUT/water_stone_showcase.mp4"
fi
