#!/usr/bin/env bash
# pso-probe sequence on windy (Git Bash). Needs: $PACK (larp's probe.bin from a
# LARP_PSO_PROBE_DIR boot), pso-probe.exe and the Agility D3D12\ folder in $DIR.
# Every step runs a copy of the probe under a name of its own, so each starts
# with a cold NVIDIA driver cache (the driver keys DXCache by executable).
# Nothing here touches larp's caches, C:\larp\data or existing DXCache files.
set -u
DIR=${DIR:-/c/larp/probe}
PACK=${PACK:-$DIR/probe.bin}
OUT=$DIR/out-$(date +%H%M%S)
mkdir -p "$OUT"
cd "$DIR" || exit 1
if tasklist //FI "IMAGENAME eq larp.exe" 2>/dev/null | grep -qi larp.exe; then echo "larp.exe is running: not starting"; exit 1; fi
dx="$LOCALAPPDATA/NVIDIA/DXCache"
ls -l --time-style=full-iso "$dx" > "$OUT/dxcache-before.txt"
run() { # name args...
  local n=$1; shift
  cp -f pso-probe.exe "probe-$n.exe"
  echo "== $n: $*" | tee -a "$OUT/steps.txt"
  ./"probe-$n.exe" "$@" > "$OUT/$n.csv" 2>&1
  grep -E '^(summary|shader cache|disable|perturbed|library|records)' "$OUT/$n.csv" | tee -a "$OUT/steps.txt"
}
run a "$PACK" caps
# 0. sampler-order correctness on this GPU/driver (needs no pack): a writer
#    process, then readers with the same and with a shifted static sampler order
run s1 x samplertest write "$OUT/st"
grep '^samplertest' "$OUT/s1.csv" | tee -a "$OUT/steps.txt"
run s2 x samplertest read "$OUT/st"
grep '^samplertest' "$OUT/s2.csv" | tee -a "$OUT/steps.txt"
run s3 x samplertest read "$OUT/st" --perturb 10
grep '^samplertest' "$OUT/s3.csv" | tee -a "$OUT/steps.txt"
if [ ! -f "$PACK" ]; then echo "no pack at $PACK: stopping after the sampler test"; ls -l --time-style=full-iso "$dx" > "$OUT/dxcache-after.txt"; exit 0; fi
# 1. cold compile without a blob, keeping the blobs this order makes
run b "$PACK" capture "$OUT/own.bin"
# 2. those blobs, same static sampler order, cold driver cache
run c "$OUT/own.bin" blob --repeat
# 3. the same blobs with every static sampler 7 slots later
run d "$OUT/own.bin" blob --perturb 7
# 4. larp's own blobs (made in larp's order), cold driver cache
run e "$PACK" blob
# 5. warm driver cache, no blob (b's cache)
cp -f pso-probe.exe probe-b.exe; ./probe-b.exe "$PACK" noblob > "$OUT/b2.csv" 2>&1; grep '^summary' "$OUT/b2.csv" | tee -a "$OUT/steps.txt"
# 6. a pipeline library: stored, then loaded in a cold process, then loaded with samplers moved
run f "$OUT/own.bin" libstore "$OUT/own.plib"
run g "$OUT/own.bin" libload "$OUT/own.plib"
run h "$OUT/own.bin" libload "$OUT/own.plib" --perturb 7
ls -l --time-style=full-iso "$dx" > "$OUT/dxcache-after.txt"
diff "$OUT/dxcache-before.txt" "$OUT/dxcache-after.txt" > "$OUT/dxcache-diff.txt"
echo "results in $OUT"
