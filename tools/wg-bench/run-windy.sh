#!/usr/bin/env bash
# wg-bench on windy (Git Bash), at a GPU green light only. Needs wg-bench.exe
# and the Agility D3D12\ folder (1.613+) in $DIR. Touches nothing of larp's.
set -u
DIR=${DIR:-/c/larp/wg-bench}
OUT=$DIR/out-$(date +%H%M%S)
mkdir -p "$OUT"
cd "$DIR" || exit 1
if tasklist //FI "IMAGENAME eq larp.exe" 2>/dev/null | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
nvidia-smi --query-gpu=name,driver_version,clocks.gr,temperature.gpu --format=csv > "$OUT/gpu.csv" 2>&1
# 1. correctness under the debug layer (slow; few iterations)
./wg-bench.exe --debug --iters 2 > "$OUT/debug.txt" 2>&1; echo "debug exit $?" | tee -a "$OUT/steps.txt"
# 2. timing, three times
for i in 1 2 3; do
  ./wg-bench.exe --iters 50 > "$OUT/run$i.txt" 2>&1; echo "run$i exit $?" | tee -a "$OUT/steps.txt"
done
# 3. fewer programs (closer to the same-pipeline runs DRAW_BATCH already batches) and a shallow chain
./wg-bench.exe --pipelines 4 --iters 50 > "$OUT/p4.txt" 2>&1
./wg-bench.exe --levels 3 --iters 50 > "$OUT/l3.txt" 2>&1
grep -h -E "^(adapter|shader model|state object|summary|verify)" "$OUT"/run1.txt | tee -a "$OUT/steps.txt"
echo "results in $OUT"
