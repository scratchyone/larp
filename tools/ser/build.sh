#!/usr/bin/env bash
# Builds the SM 6.9 ray generation builds of the compute replacements (crates/larp-gpu/src/ser.rs)
# into <out>/ser and <out>/ser/heap-2097152, beside the replacements the larp build writes.
#
#   tools/ser/build.sh [out]        out: the replacements' folder, default target/shader-replace
#
# Needs a dxc that targets lib_6_9 (DXC 1.9 or later; checked with 1.10.2611), named by DXC, and dxv
# beside it (or named by DXV) for validation. apps/larp/build.rs does not build these: the Windows SDK's
# dxc 1.8 has no shader model 6.9.
#
# LARP_SER_SITES (bit site-1 per reordering site, default 0x7F) and LARP_SER_HINT (default 1) pick the
# variant; LARP_RT_COUNTS=1 builds the diagnostics flavour, as a `--features diagnostics` larp needs.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-$root/target/shader-replace}
dxc=${DXC:-dxc}
dxv=${DXV:-$(dirname "$(command -v "$dxc")")/dxv}
sites=${LARP_SER_SITES:-0x7F}
hint=${LARP_SER_HINT:-1}
extra=()
[ "${LARP_RT_COUNTS:-0}" = 1 ] && extra+=(-DLARP_RT_COUNTS)
for src in "$root"/shaders/ser/*.raygen.hlsl; do
    name=$(basename "$src" .hlsl)
    for heap in 1000000 2097152; do
        dir=$out/ser
        [ "$heap" = 2097152 ] && dir=$out/ser/heap-2097152
        mkdir -p "$dir"
        "$dxc" -nologo -T lib_6_9 -HV 2021 -O3 -Qstrip_reflect -Qstrip_debug \
            "-DLARP_VIEW_HEAP_SIZE=${heap}u" "-DLARP_SER_SITES=${sites}u" "-DLARP_SER_HINT=$hint" ${extra[@]+"${extra[@]}"} \
            "$src" -Fo "$dir/$name.dxil"
        "$dxv" "$dir/$name.dxil" | tail -1
        echo "$dir/$name.dxil"
    done
done
