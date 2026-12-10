#!/usr/bin/env bash
# wg-exact on windy (Git Bash), in a GPU slot only. Needs wg-exact.exe in $DIR
# and the Agility D3D12\ folder (1.613+; taken from wg-bench's if missing).
# Opens no window; touches nothing of larp's; seconds per step.
set -u
DIR=${DIR:-/c/larp/wg-exact}
OUT=$DIR/out-$(date +%H%M%S)
mkdir -p "$OUT"
cd "$DIR" || exit 1
if tasklist //FI "IMAGENAME eq larp.exe" 2>/dev/null | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
[ -d D3D12 ] || cp -r /c/larp/wg-bench/D3D12 . || { echo "no Agility D3D12 folder"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/gpu.csv" 2>&1
# 1. correctness under the debug layer: 400 dispatches, 2 runs
./wg-exact.exe --debug --iters 1 > "$OUT/debug.txt" 2>&1; echo "debug exit $?" | tee -a "$OUT/steps.txt"
# 2. correctness and timing without it: 400 / 3000 dispatches, other seeds
./wg-exact.exe --iters 30 > "$OUT/d400.txt" 2>&1; echo "d400 exit $?" | tee -a "$OUT/steps.txt"
./wg-exact.exe --iters 30 --dispatches 3000 --seed 7 > "$OUT/d3000.txt" 2>&1; echo "d3000 exit $?" | tee -a "$OUT/steps.txt"
./wg-exact.exe --iters 30 --dispatches 100 --max-groups 64 --seed 3 > "$OUT/d100g64.txt" 2>&1; echo "d100g64 exit $?" | tee -a "$OUT/steps.txt"
grep -h -E "^(adapter|work graphs|state object|timing|verify|MISMATCH|MODEL|error)" "$OUT"/*.txt | tee -a "$OUT/steps.txt"
echo "results in $OUT"
