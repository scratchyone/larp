#!/usr/bin/env bash
# Compiles wg-bench's shaders into shaders/bin (committed: the bench is a
# Windows program with no compiler of its own) and validates every blob
# with dxv. Needs DXC 1.8.2403 or later (lib_6_8); checked with 1.10.2611.
# DXC=/opt/dxc/bin/dxc DXV=/opt/dxc/bin/dxv ./build.sh
set -euo pipefail
cd "$(dirname "$0")"
DXC=${DXC:-dxc}
DXV=${DXV:-dxv}
mkdir -p bin
"$DXC" --version 2>&1 | head -1
for v in $(seq 0 31); do
  "$DXC" -nologo -T cs_6_6 -E main -O3 -D VARIANT="$v" -Fo "bin/cs$v.dxil" cs.hlsl
done
"$DXC" -nologo -T lib_6_8 -O3 -Fo bin/graph.dxil graph.hlsl
# The same library as lib_6_9, validated only: the bench loads lib_6_8.
tmp=$(mktemp -d)
"$DXC" -nologo -T lib_6_9 -O3 -Fo "$tmp/graph69.dxil" graph.hlsl
for f in bin/*.dxil "$tmp/graph69.dxil"; do
  "$DXV" "$f" > /dev/null || { echo "dxv failed: $f"; exit 1; }
done
rm -rf "$tmp"
echo "dxv: $(ls bin/*.dxil | wc -l) blobs and the lib_6_9 library valid"
