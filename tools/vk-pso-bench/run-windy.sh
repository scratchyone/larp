#!/usr/bin/env bash
# vk-pso-bench + pso-probe on windy (Git Bash), one exclusive slot.
#   PACK=<probe.bin> DXS=<dxil-spirv.exe> PSO=<pso-probe.exe> [N=334] [BUDGET=900] [DIR=/c/larp/probe/HOME-3066] ./run-windy.sh
# Steps run in priority order and the script stops starting new ones after BUDGET seconds.
# Every Vulkan step gets an empty NVIDIA shader disk cache dir of its own
# (__GL_SHADER_DISK_CACHE_PATH), except the steps that measure a warm cache. The
# NVIDIA Vulkan cache hits across renamed exes (HOME-2966), so a renamed exe alone
# is not cold. Every D3D12 step runs a renamed exe (DXCache is keyed per exe).
# If larp.exe or PlayGTAVI.exe starts, the running step is killed by its exact
# PID and the script exits. It deletes the subset pack, SPIR-V, caches and
# binaries at the end and keeps only CSVs and logs.
set -u
DIR=${DIR:-/c/larp/probe/HOME-3066}
N=${N:-334}
BUDGET=${BUDGET:-900}
: "${PACK:?PACK=probe.bin}" "${DXS:?DXS=dxil-spirv.exe}" "${PSO:?PSO=pso-probe.exe}"
TAG=$(date +%m%d%H%M%S)
OUT=$DIR/out-$TAG
W=$DIR/work
mkdir -p "$OUT" "$W"
cd "$DIR" || exit 1
T0=$(date +%s)
game() { tasklist 2>/dev/null | grep -qiE '^(larp|PlayGTAVI)\.exe'; }
cleanup() {
  cp "$W"/records.csv "$W"/shaders.csv "$OUT"/ 2>/dev/null
  rm -rf "$W" "$DIR"/vkb_*.exe "$DIR"/psob_*.exe
  echo "cleanup done $(date +%T)" >> "$OUT/steps.txt"
}
trap cleanup EXIT
# pso-probe loads the Agility SDK from D3D12\ beside the exe.
[ -d "$DIR/D3D12" ] || cp -r "$(dirname "$PSO")/D3D12" "$DIR/D3D12"
if game; then echo "game running: not starting" | tee "$OUT/steps.txt"; exit 1; fi
nv=$LOCALAPPDATA/NVIDIA
du -s "$nv"/GLCache "$nv"/DXCache 2>/dev/null > "$OUT/nvcache-before.txt"
# step <name> <exe-src> <gl-cache: fresh|reuse:<name>|off> args...
step() {
  local n=$1 src=$2 gl=$3; shift 3
  local el=$(( $(date +%s) - T0 ))
  if [ "$el" -ge "$BUDGET" ]; then echo "== $n skipped (budget, ${el}s)" | tee -a "$OUT/steps.txt"; return; fi
  if game; then echo "game started: stopping before $n" | tee -a "$OUT/steps.txt"; exit 1; fi
  local exe="$DIR/$( [ "$src" = "$PSO" ] && echo psob || echo vkb )_${TAG}_$n.exe"
  cp -f "$src" "$exe"
  local env=()
  case $gl in
    fresh) mkdir -p "$W/gl-$n"; env=(__GL_SHADER_DISK_CACHE_PATH="$(cygpath -w "$W/gl-$n")") ;;
    reuse:*) env=(__GL_SHADER_DISK_CACHE_PATH="$(cygpath -w "$W/gl-${gl#reuse:}")") ;;
    off) env=(__GL_SHADER_DISK_CACHE=0) ;;
  esac
  echo "== $n [$gl] $* ($(date +%T), ${el}s)" | tee -a "$OUT/steps.txt"
  env "${env[@]}" "$exe" "$@" > "$OUT/$n.csv" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 1
    if game; then kill $pid; echo "game started: killed $n (pid $pid)" | tee -a "$OUT/steps.txt"; exit 1; fi
  done
  wait $pid; echo "rc $?" >> "$OUT/steps.txt"
  grep -E '^(summary|total|cache|binaries|note|error|context|subset|records|pack|parts|spirv|done|device|features|gpl,|shader-object|layout)' "$OUT/$n.csv" | tee -a "$OUT/steps.txt"
  [ "$gl" = fresh ] && { du -s "$W/gl-$n" >> "$OUT/steps.txt"; ls "$W/gl-$n" | head -3 >> "$OUT/steps.txt"; }
  rm -f "$exe"
  for f in "$W"/items-*.csv "$W"/stats-*.csv; do [ -f "$f" ] && mv "$f" "$OUT/$n.$(basename "$f")"; done
}
V=$DIR/vk-pso-bench.exe
SUB=$W/subset.bin
step subset "$V" off "$PACK" subset --out "$W" --per-kind "$N"
[ -f "$SUB" ] || { echo "no subset: stopping" | tee -a "$OUT/steps.txt"; exit 1; }
step caps "$V" fresh "$SUB" caps --out "$W"
step convert "$V" off "$SUB" convert --out "$W" --dxil-spirv "$DXS" --threads 6
cp "$W"/records.csv "$OUT"/ 2>/dev/null
# 1. Cold, one thread: D3D12 like-for-like, then each Vulkan form.
step d3d-noblob "$PSO" off "$SUB" noblob
step pipe1 "$V" fresh "$SUB" pipe --out "$W" --cache "$W/vk.cache"
step pipe1-warm "$V" reuse:pipe1 "$SUB" pipe --out "$W"
step pipe1-appcache "$V" fresh "$SUB" pipe --out "$W" --cache "$W/vk.cache"
step pipe1-gloff "$V" off "$SUB" pipe --out "$W"
step shobj1 "$V" fresh "$SUB" shobj --out "$W" --binaries "$W/bin"
step gpl1 "$V" fresh "$SUB" gpl --out "$W"
step gpllto1 "$V" fresh "$SUB" gpl --out "$W" --lto --stats
# 2. Parallel compile, cold.
step d3d-par8 "$PSO" off "$SUB" par --threads 8
step pipe8 "$V" fresh "$SUB" pipe --out "$W" --threads 8
step shobj8 "$V" fresh "$SUB" shobj --out "$W" --threads 8
step gpl8 "$V" fresh "$SUB" gpl --out "$W" --threads 8
step pipe12 "$V" fresh "$SUB" pipe --out "$W" --threads 12
step d3d-par12 "$PSO" off "$SUB" par --threads 12
# 3. Warm forms and stats.
step shobj1-binaries "$V" fresh "$SUB" shobj --out "$W" --binaries "$W/bin"
step pipestats8 "$V" fresh "$SUB" pipe --out "$W" --threads 8 --stats
du -s "$nv"/GLCache "$nv"/DXCache 2>/dev/null > "$OUT/nvcache-after.txt"
echo "total $(( $(date +%s) - T0 )) s; results in $OUT" | tee -a "$OUT/steps.txt"
