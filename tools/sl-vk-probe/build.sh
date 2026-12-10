#!/usr/bin/env bash
# Build sl-vk-probe.exe on a boat box: shaders with dxc (SPIR-V + DXIL, row-major),
# then the Windows exe with cargo xwin.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p shaders/out
for s in gen encode load; do
  dxc -T cs_6_0 -E main -Zpr -O3 -spirv -fspv-target-env=vulkan1.3 -Fo shaders/out/$s.spv shaders/$s.hlsl
  dxc -T cs_6_0 -E main -Zpr -O3 -Fo shaders/out/$s.dxil shaders/$s.hlsl
done
if command -v spirv-val >/dev/null; then for s in gen encode load; do spirv-val --target-env vulkan1.3 shaders/out/$s.spv; done; fi
ls -la shaders/out
CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} nice -n 10 cargo xwin build --release --target x86_64-pc-windows-msvc
ls -la "${CARGO_TARGET_DIR:-target}/x86_64-pc-windows-msvc/release/sl-vk-probe.exe"
