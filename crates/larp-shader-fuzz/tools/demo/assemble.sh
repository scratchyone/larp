#!/bin/bash
# Assembles tools/demo/*.s (GFX10.3, wave32) into containers with `fuzz-diff mkcs`.
# assemble.sh <fuzz-diff> <out dir>
set -e
here=$(cd "$(dirname "$0")" && pwd)
fd=$1; out=$2; mkdir -p "$out"
tmp=$(mktemp -d)
for s in "$here"/*.s; do
  n=$(basename "$s" .s)
  (cd "$here" && llvm-mc -triple=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize32,-wavefrontsize64 -filetype=obj "$s" -o "$tmp/$n.o")
  llvm-objcopy -O binary --only-section=.text "$tmp/$n.o" "$tmp/$n.bin"
  lds=""; [ "$n" = lds ] && lds="--lds 512"
  "$fd" mkcs "$tmp/$n.bin" "$out/$n" --threads 64 --vgprs 32 $lds
done
rm -rf "$tmp"
ls "$out"
