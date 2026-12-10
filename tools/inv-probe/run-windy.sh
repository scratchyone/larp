#!/usr/bin/env bash
# SCR-1655 invariance probe (Git Bash on windy). Headless, no window, ~5 s of GPU.
# Writes only under this folder. Refuses while larp.exe runs.
set -u
DIR=/c/larp/probe/SCR-1655
cd "$DIR" || exit 1
if MSYS_NO_PATHCONV=1 tasklist.exe /FI "IMAGENAME eq larp.exe" /NH | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
OUT=$DIR/out-$(date +%H%M%S); mkdir -p "$OUT"
./inv-probe.exe "$OUT" --n 4194304 dxil/*.dxil | tee "$OUT/result.csv"
rm -f "$OUT"/*.out
echo DONE "$OUT"
