#!/usr/bin/env bash
# nrc-vk-bench sequence on windy (Git Bash), for the retail NVIDIA driver.
# Needs only nrc-vk-bench.exe in $DIR (vulkan-1.dll comes with the driver).
# Run only with Captain Neon's GPU token; it touches nothing outside $DIR.
set -u
DIR=${DIR:-/c/larp/nrc-vk}
OUT=$DIR/out-$(date +%H%M%S)
mkdir -p "$OUT"
cd "$DIR" || exit 1
B=./nrc-vk-bench.exe
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv > "$OUT/gpu.csv" 2>&1
$B info                                   > "$OUT/info.txt" 2>&1
$B selftest                               > "$OUT/selftest.txt" 2>&1
# 4 Adam steps x 8192 rows per frame (1.57% of 1920x1088), sweep the per-workgroup tile loops
$B bench --steps 4 --batch 8192  --csv "$OUT/bench-4x8192.csv"  > "$OUT/bench-4x8192.txt" 2>&1
# 1 Adam step x 32768 rows per frame (same rows, a quarter of the optimizer passes)
$B bench --steps 1 --batch 32768 --csv "$OUT/bench-1x32768.csv" > "$OUT/bench-1x32768.txt" 2>&1
$B converge --frames 240 --event 120 --out "$OUT/converge" > "$OUT/converge.txt" 2>&1
grep -E "PASS|FAIL" "$OUT/selftest.txt" | tail -1
grep -A1 "^best" "$OUT"/bench-*.txt
echo "results in $OUT"
