#!/bin/sh
# Regenerates detile.hlsl and detile.spv from larp-gpu's gpu_detile.hlsl
# (dxc 1.10 with SPIR-V; spirv-val).
set -e
cd "$(dirname "$0")"
python3 vk_detile.py ../../larp-gpu/src/gpu_detile.hlsl detile.hlsl
dxc -T cs_6_6 -E main -HV 2021 -spirv -fspv-target-env=vulkan1.3 detile.hlsl -Fo detile.spv
spirv-val --target-env vulkan1.3 detile.spv
sha256sum ../../larp-gpu/src/gpu_detile.hlsl | cut -d' ' -f1 > detile.source.sha256
