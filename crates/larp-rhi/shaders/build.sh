#!/bin/sh
# Regenerates the committed .dxil/.spv beside each .hlsl (dxc 1.10 with SPIR-V).
set -e
cd "$(dirname "$0")"
for f in *.hlsl; do
  case $f in cs_bda.hlsl|cs_title.hlsl) dxc -T cs_6_6 -E main -HV 2021 -spirv -fspv-target-env=vulkan1.3 $f -Fo ${f%.hlsl}.spv; spirv-val --target-env vulkan1.3 ${f%.hlsl}.spv; continue;; esac
  n=${f%.hlsl}
  case $n in cs_*) t=cs_6_6;; vs_*) t=vs_6_6;; ps_*) t=ps_6_6;; esac
  dxc -T $t -E main -HV 2021 -Qstrip_reflect -Qstrip_debug $f -Fo $n.dxil
  dxc -T $t -E main -HV 2021 -spirv -fspv-target-env=vulkan1.3 $f -Fo $n.spv
  spirv-val --target-env vulkan1.3 $n.spv
done
