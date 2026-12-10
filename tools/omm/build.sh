#!/usr/bin/env bash
# Builds the cs_6_9 opacity-micromap builds of the replacements that declare LARP_RQ_OMM (the ray query
# flags of their sites) into <out>/omm and <out>/omm/heap-2097152, beside the replacements the larp build
# writes, with LARP_RQ_OMM=", RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS" (crates/larp-gpu/src/rt/omm.rs).
#
#   tools/omm/build.sh [out]        out: the replacements' folder, default target/shader-replace
#
# Needs a dxc that targets cs_6_9 (DXC 1.9 or later; checked with 1.10.2611), named by DXC, and dxv beside
# it (or named by DXV). apps/larp/build.rs does not build these: the Windows SDK's dxc 1.8 has no shader
# model 6.9. Nothing loads them yet: a structure view with opacity micromaps is not made (the linkage
# keeps DISABLE_OMMS on every instance). LARP_RT_COUNTS=1 builds the diagnostics flavour.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-$root/target/shader-replace}
dxc=${DXC:-dxc}
dxv=${DXV:-$(dirname "$(command -v "$dxc")")/dxv}
extra=()
[ "${LARP_RT_COUNTS:-0}" = 1 ] && extra+=(-DLARP_RT_COUNTS)
for src in $(grep -l '^#ifndef LARP_RQ_OMM' "$root"/shaders/replace/*.compute.hlsl); do
    name=$(basename "$src" .hlsl)
    for heap in 1000000 2097152; do
        dir=$out/omm
        [ "$heap" = 2097152 ] && dir=$out/omm/heap-2097152
        mkdir -p "$dir"
        "$dxc" -nologo -T cs_6_9 -E main -HV 2021 -O3 -Qstrip_reflect -Qstrip_debug -I "$root/shaders/replace" \
            "-DLARP_VIEW_HEAP_SIZE=${heap}u" "-DLARP_RQ_OMM=,RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS" \
            ${extra[@]+"${extra[@]}"} "$src" -Fo "$dir/$name.dxil"
        "$dxv" "$dir/$name.dxil" | tail -1; echo
        echo "$dir/$name.dxil"
    done
done
