#!/bin/bash
# Validates the work graph nodes `larp-wgnode`'s tests wrote (`cargo test -p larp-wgnode` with LARP_NODE_OUT=<dir>)
# with dxv, and checks that each node's function is the compute program's,
# instruction for instruction (the `dxc -dumpbin` text of @main and every
# declaration, metadata ids aside).
# Usage: check-nodes.sh <dir>   (dxc and dxv on PATH)
set -u
dir=${1:?dir}
fail=0
body() { dxc -dumpbin "$1" | sed -n '/^define void @main/,/^}/p; /^declare /p; /^@/p'; }
for node in "$dir"/*.node.dxil; do
  name=$(basename "$node" .node.dxil)
  cs="$dir/$name.cs.dxil"
  if ! out=$(dxv "$node" 2>&1) || ! grep -q "Validation succeeded" <<<"$out"; then
    echo "FAIL $name: dxv: $out"; fail=1; continue
  fi
  if ! diff <(body "$cs") <(body "$node") >/dev/null; then
    echo "FAIL $name: the node's code differs from the compute program's"; diff <(body "$cs") <(body "$node") | head -20; fail=1; continue
  fi
  echo "ok   $name"
done
exit $fail
