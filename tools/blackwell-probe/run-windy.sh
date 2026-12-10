#!/usr/bin/env bash
# blackwell-probe on windy (Git Bash). Compiles pipelines only: no game, no
# draw or dispatch, nothing written outside $OUT. Needs the GPU token from the
# Captain like any other windy GPU job.
#
#   DIR=/c/larp/bwprobe ./run-windy.sh SHADERS_DIR            # one set
#   DIR=/c/larp/bwprobe ./run-windy.sh BEFORE_DIR AFTER_DIR   # a before/after pair
set -u
DIR=${DIR:-/c/larp/bwprobe}
EXE=$DIR/blackwell-probe.exe
OUT=$DIR/out-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT/ir"
if tasklist //FI "IMAGENAME eq larp.exe" 2>/dev/null | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
"$EXE" devices | tee "$OUT/devices.txt"
if [ $# -ge 2 ]; then
  "$EXE" measure --before "$1" --after "$2" --json "$OUT/pair.json" --md "$OUT/pair.md" --ir-dir "$OUT/ir" 2> "$OUT/log.txt"
else
  "$EXE" measure "${1:?shader directory}" --json "$OUT/measure.json" --md "$OUT/measure.md" --ir-dir "$OUT/ir" 2> "$OUT/log.txt"
fi
echo "exit $?; results in $OUT"
tail -3 "$OUT/log.txt"
