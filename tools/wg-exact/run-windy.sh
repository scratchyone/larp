#!/usr/bin/env bash
# wg-exact on windy (Git Bash), in a GPU slot only. Needs wg-exact.exe in $DIR
# and the Agility D3D12\ folder (1.613+; taken from wg-bench's if missing).
# Opens no window; touches nothing of larp's.
set -u
DIR=${DIR:-/c/larp/wg-exact}
OUT=$DIR/out-$(date +%H%M%S)
mkdir -p "$OUT"
cd "$DIR" || exit 1
if tasklist //FI "IMAGENAME eq larp.exe" 2>/dev/null | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
[ -d D3D12 ] || cp -r /c/larp/wg-bench/D3D12 . || { echo "no Agility D3D12 folder"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/gpu.csv" 2>&1
# 1. correctness: one node per dispatch (state objects take seconds per 100 nodes here), debug layer first
./wg-exact.exe --debug --iters 1 --dispatches 48 > "$OUT/debug.txt" 2>&1; echo "debug exit $?" | tee -a "$OUT/steps.txt"
./wg-exact.exe --iters 10 --dispatches 96 --seed 7 > "$OUT/d96.txt" 2>&1; echo "d96 exit $?" | tee -a "$OUT/steps.txt"
# 2. the tail's shape, one node per program: levels of 8, 32, 128, 512 dispatches
./wg-exact.exe --iters 30 --tail 256 > "$OUT/tail.txt" 2>&1; echo "tail exit $?" | tee -a "$OUT/steps.txt"
grep -h -E "^(adapter|work graphs|state object|timing|verify|program|tail|MISMATCH|MODEL|error|graph run|plain run)" "$OUT"/*.txt | tee -a "$OUT/steps.txt"
echo "results in $OUT"
