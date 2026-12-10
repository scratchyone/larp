#!/bin/bash
# Differential run of two larp translator revisions on a corpus of console containers.
#
#   diff-revs.sh --old <rev>[+<patch>] --new <rev>[+<patch>] --corpus <dir> --work <dir> [--seeds N] [--jobs N] [--translate-only]
#
# OLD_ENV / NEW_ENV (e.g. NEW_ENV="LARP_OPT_MEM_GROUPS=1") are set only for that side's translate,
# so an opt-in lowering bit can be tested against the same revision with it off.
#
# For each side: a git worktree of <rev> under <work>, this checkout's crates/larp-shader-fuzz
# laid over it (so any revision gets the same `fuzz-diff translate`), the optional patch applied,
# `fuzz-diff` built and run (`translate`). Then the harness's own Windows build runs both
# translations under Wine + vkd3d-proton + lavapipe (`exec`), and `report` adds DXIL counts and
# dxv. Needs: git, cargo with the x86_64-pc-windows-gnu target, mingw-w64, wine, Mesa lavapipe,
# vkd3d-proton (VKD3D=<dir with x64/d3d12.dll>), lavapipe patched for 32/64-lane compute waves
# (LVP_ICD=<icd json>, tools/build-lavapipe.sh), DXC for Linux (DXC=<dir with bin/dxc, bin/dxv>).
# See ../DIFF.md.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
harness=$(cd "$here/.." && pwd)            # crates/larp-shader-fuzz
repo=$(cd "$harness/../.." && pwd)
seeds=4; jobs=$(nproc); old=""; new=""; corpus=""; work=""; tonly=""
while [ $# -gt 0 ]; do
  case $1 in
    --old) old=$2; shift 2;; --new) new=$2; shift 2;; --corpus) corpus=$(realpath "$2"); shift 2;;
    --work) mkdir -p "$2"; work=$(realpath "$2"); shift 2;; --translate-only) tonly=1; shift;; --seeds) seeds=$2; shift 2;; --jobs) jobs=$2; shift 2;;
    *) echo "unknown $1"; exit 2;;
  esac
done
[ -n "$old" ] && [ -n "$new" ] && [ -n "$corpus" ] && [ -n "$work" ] || { sed -n 2,12p "$0"; exit 2; }
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$work/target}
VKD3D=${VKD3D:?set VKD3D to an unpacked vkd3d-proton release}
DXC=${DXC:-}
mkdir -p "$work/bin"

side() { # side <label> <rev[+patch]>
  local label=$1 spec=$2 rev patch wt
  rev=${spec%%+*}; patch=""; [[ $spec == *+* ]] && patch=${spec#*+}
  wt=$work/wt-$label
  if [ ! -d "$wt" ]; then git -C "$repo" worktree add -q --detach "$wt" "$rev"; else git -C "$wt" checkout -q --detach "$rev" && git -C "$wt" checkout -q -- . ; fi
  rm -rf "$wt/crates/larp-shader-fuzz"
  cp -r "$harness" "$wt/crates/larp-shader-fuzz"
  if [ -n "$patch" ]; then git -C "$wt" apply "$(realpath "$patch")"; fi
  local t0=$(date +%s.%N)
  # One target dir per side: cargo keys workspace crates by their path inside the
  # workspace, so two worktrees sharing a target dir share artifacts, and an older
  # checkout's sources look fresh next to the other side's build (its mtimes are
  # older): one side would silently run the other side's translator.
  (cd "$wt" && CARGO_TARGET_DIR="$CARGO_TARGET_DIR/side-$label" cargo build -q --release -p larp-shader-fuzz --bin fuzz-diff)
  cp "$CARGO_TARGET_DIR/side-$label/release/fuzz-diff" "$work/bin/fuzz-diff-$label"
  echo "[$label] $spec built in $(echo "$(date +%s.%N) - $t0" | bc) s"
  rm -rf "$work/run-$label"
  local extra=""; [ "$label" = old ] && extra=${OLD_ENV:-}; [ "$label" = new ] && extra=${NEW_ENV:-}
  env $extra "$work/bin/fuzz-diff-$label" translate "$corpus" "$work/run-$label" --rev "$spec ($(git -C "$wt" rev-parse --short HEAD))${extra:+ $extra}" --jobs "$jobs"
}
# REUSE=1: keep run-old/ and run-new/ from an earlier run (executor or report changes only).
if [ "${REUSE:-0}" != 1 ]; then side old "$old"; side new "$new"; fi
# How many translations the change touches at all (identical DXIL needs no execution).
nd=0; nt=0
for f in "$work"/run-old/*.dxil; do nt=$((nt + 1)); cmp -s "$f" "$work/run-new/$(basename "$f")" || nd=$((nd + 1)); done
echo "dxil: $nd of $nt translations differ between old and new"
if [ -n "$tonly" ]; then exit 0; fi

# The harness: this checkout, Windows build.
(cd "$repo" && CARGO_TARGET_DIR="$CARGO_TARGET_DIR/harness" cargo build -q --release -p larp-shader-fuzz --features exec --target x86_64-pc-windows-gnu --bin fuzz-diff)
cp "$CARGO_TARGET_DIR/harness/x86_64-pc-windows-gnu/release/fuzz-diff.exe" "$work/bin/"
cp "$VKD3D"/x64/d3d12.dll "$VKD3D"/x64/d3d12core.dll "$work/bin/"
z() { echo "Z:${1//\//\\}"; }
rm -rf "$work/exec"; mkdir -p "$work/exec"
t0=$(date +%s.%N)
# One Wine process per core, each a shard of the corpus (a small dispatch keeps lavapipe on one core).
shards=${SHARDS:-$(nproc)}
for i in $(seq 0 $((shards - 1))); do
  (
    # A program that kills the executor is listed in crashed.<i> and the shard resumes after it.
    for attempt in $(seq 1 100); do
      if (cd "$work/bin" && timeout "${EXEC_TIMEOUT:-3600}" env VK_DRIVER_FILES=${LVP_ICD:?set LVP_ICD to the wide-wave lavapipe ICD json (tools/setup-box.sh)} \
        WINEDLLOVERRIDES="d3d12,d3d12core=n" LP_NATIVE_VECTOR_WIDTH=${LANES_BITS:-1024} VKD3D_DEBUG=none WINEDEBUG=-all \
        wine fuzz-diff.exe exec --corpus "$(z "$corpus")" --old "$(z "$work/run-old")" --new "$(z "$work/run-new")" \
          --out "$(z "$work/exec")" --seeds "$seeds" --shard "$i/$shards" ${EXEC_ARGS:-} >> "$work/exec/log.$i" 2>&1) \
         && [ ! -f "$work/exec/progress.$i" ]; then break; fi
      [ -f "$work/exec/progress.$i" ] && { cat "$work/exec/progress.$i"; echo; } >> "$work/exec/crashed.$i"
    done
  ) &
done
wait
{ head -1 "$work/exec/exec.0.tsv"; for f in "$work"/exec/exec.*.tsv; do tail -n +2 "$f"; done | sort -t$'\t' -k1,1 -u; } > "$work/exec/exec.tsv"
# A comparison of two identical translators proves nothing: say so.
nd=0; for f in "$work"/run-old/*.dxil; do cmp -s "$f" "$work/run-new/$(basename "$f")" || nd=$((nd + 1)); done
echo "translations whose DXIL differs between old and new: $nd"
n=$(($(wc -l < "$work/exec/exec.tsv") - 1)); secs=$(echo "$(date +%s.%N) - $t0" | bc)
cat "$work"/exec/crashed.* 2>/dev/null | sed 's/^/executor crashed on: /' || true
echo "exec: $n programs x 2 translations x $seeds seeds in $secs s ($(echo "scale=2; $n / $secs" | bc) programs/s, $shards processes)"
rep=()
if [ -n "$DXC" ]; then rep=(--dxc "$DXC/bin/dxc" --dxv "$DXC/bin/dxv"); export LD_LIBRARY_PATH=$DXC/lib:${LD_LIBRARY_PATH:-}; fi
"$work/bin/fuzz-diff-new" report --corpus "$corpus" --old "$work/run-old" --new "$work/run-new" --exec "$work/exec" "${rep[@]}"
echo "report: $work/exec/report.tsv, $work/exec/summary.md"
