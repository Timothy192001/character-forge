#!/bin/sh
# Double-click: puts the fighters, the moves and their list into the game, in public/models/forge/.
# The battlegear and samurai outfits and the gear stay here: the game takes every fighter file it finds for one more fighter and has no way to choose clothes yet.
# Nothing is deleted: what lay there before moves into _to_delete/ in this folder, with the date on it.
cd "$(dirname "$0")" || exit 1
here=$(pwd)

stop() { echo; echo "$1"; printf 'Press Return to close. '; read -r _; exit "$2"; }
is_game() { [ -d "$1/public/models" ] && grep -q '"elemental-bastions"' "$1/package.json" 2>/dev/null; }

for f in bending/animation-manifest.json bending/fighters/stone.glb bending/packs/locomotion.glb; do
  [ -f "$f" ] || stop "$f is missing, so there is nothing to copy. Ask Claude to build the bending library." 1
done

game=""
for d in "$1" "$here/../elemental-bastions" "$HOME/Downloads/elemental-bastions"; do
  if [ -n "$d" ] && is_game "$d"; then game=$(cd "$d" && pwd); break; fi
done
while [ -z "$game" ]; do
  echo "Where is the game? Drag its folder (elemental-bastions) into this window and press Return."
  printf 'Only Return stops here: '
  read d || d=""          # without -r on purpose: a dragged folder comes with a backslash before each blank
  d=${d#\'}; d=${d%\'}
  [ -n "$d" ] || stop "Stopped. Nothing was copied." 1
  if is_game "$d"; then game=$(cd "$d" && pwd); else echo "That is not the game's folder: $d"; echo; fi
done

to="$game/public/models/forge"
old="$here/_to_delete/forge $(date '+%Y-%m-%d %H.%M.%S')"
mkdir -p "$to" || stop "I can't write into $to" 1
for f in "$to"/*; do
  case "$f" in
    *.txt) ;;                                            # the game's own notes stay
    *) if [ -e "$f" ]; then mkdir -p "$old" && mv "$f" "$old/" || stop "I can't move $f" 1; fi ;;
  esac
done
mkdir -p "$to/fighters" "$to/packs" &&
  cp bending/animation-manifest.json "$to/" &&
  cp bending/fighters/*.glb "$to/fighters/" &&
  rm -f "$to"/fighters/*_battlegear.glb "$to"/fighters/*_samurai.glb &&
  cp bending/packs/*.glb "$to/packs/" || stop "Copying failed. What was there before is in: $old" 1

echo "Copied into: $to"
if [ -d "$old" ]; then echo "What was there before is in: $old"; fi
echo
if [ -f "$game/tools/forge/check.ts" ]; then
  if [ -d "$game/node_modules" ]; then
    echo "The game looks the files over..."
    (cd "$game" && npm run -s forge:check) || stop "The game's own check found something that would not play (see above)." 1
  else
    echo "To let the game look them over: run npm install and then npm run forge:check in its folder."
  fi
  stop "Done. Start or publish the game as usual." 0
fi
stop "The files are in place, but this copy of the game cannot read them yet. The part that reads them is in the
game's branch claude/sharp-hopper-3cft6f: merge that first, then start or publish the game as usual." 0
