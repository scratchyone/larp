#!/usr/bin/env bash
# HOME-3022 headless probe (Git Bash on windy). No windows, no writes outside this folder,
# nothing in C:\larp\data or larp's caches. ~2-4 min of GPU. Refuses while larp.exe runs.
set -u
DIR=/c/larp/probe/HOME-3022
cd "$DIR" || exit 1
if MSYS_NO_PATHCONV=1 tasklist.exe /FI "IMAGENAME eq larp.exe" /NH | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
OUT=$DIR/out-$(date +%H%M%S); mkdir -p "$OUT"
T=$(date +%s)
# 1. synthetic fast vs precise pairs, cold driver cache (fresh exe name), blobs + GPU timing
cp -f sass-probe.exe "sp-$T.exe"
./"sp-$T.exe" "$OUT/synth" --groups 8192 --iters 4096 --reps 15 dxil/*.dxil > "$OUT/synth.csv" 2>&1
cat "$OUT/synth.csv"
# 2. real title pipelines from the Dec 6 probe pack: driver blobs (machine code) for compute + mesh
cp -f /c/larp/probe/probe-a.exe "pp-$T.exe"
./"pp-$T.exe" /c/larp/probe/probe.bin capture "$OUT/capture-compute.bin" --only compute --limit 300 > "$OUT/capture-compute.csv" 2>&1
./"pp-$T.exe" /c/larp/probe/probe.bin capture "$OUT/capture-mesh.bin" --only mesh --limit 300 > "$OUT/capture-mesh.csv" 2>&1
grep -E '^(summary|records)' "$OUT"/capture-*.csv
rm -f "sp-$T.exe" "pp-$T.exe"
ls -la "$OUT" | head; du -sh "$OUT"
echo DONE "$OUT"
