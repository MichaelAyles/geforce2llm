#!/bin/sh
# Rebuild index.html (the hover/checklist placement page) from the board and the fab BOM/CPL.
# Needs KiCad's Python (pcbnew). Run from anywhere: hw/placement/build.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
HW=$(dirname "$HERE")
TMP=$(mktemp -d)
python3 "$HERE/extract.py" "$HW/kicad/geforce2llm.kicad_pcb" "$HW/fab" "$TMP/board.json"
python3 - "$HERE/template.html" "$TMP/board.json" "$HERE/index.html" <<'PY'
import sys
t, d, out = sys.argv[1:]
open(out, "w").write(open(t).read().replace("__DATA__", open(d).read().replace("</", "<\\/")))
PY
rm -rf "$TMP"
echo "wrote $HERE/index.html"
