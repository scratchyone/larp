#!/bin/bash
# HOME-3069 G5b package (synthetic). Runs on gtasix-pool-13 in /home/user/work/HOME-3069.
set -e
cd /home/user/work/HOME-3069
DXS=$PWD/dxil-spirv/build/dxil-spirv
rm -rf g5bgen pkgb && mkdir -p pkgb/dxil pkgb/spv pkgb/inputs
python3 src/gen_g5b.py g5bgen
cp gen/inputs/*.bin pkgb/inputs/
while IFS=$'\t' read -r n cls mode where; do
  dxc -T cs_6_6 -E main -O3 -Gis -HV 2021 g5bgen/hlsl/$n.hlsl -Fo pkgb/dxil/$n.dxil > /dev/null 2> g5bgen/$n.err || { echo "dxc FAIL $n"; cat g5bgen/$n.err | head -5; }
  $DXS pkgb/dxil/$n.dxil --output pkgb/spv/$n.spv --root-constant 0 0 0 4 --ssbo-uav > /dev/null 2>&1 || echo "dxil-spirv FAIL $n"
done < g5bgen/jobs.tsv
{
  echo "# D3D12 side of G5b (HOME-3069)"
  while IFS=$'\t' read -r n cls mode where; do
    [ $where = both ] || continue
    if [ $mode = exact ]; then echo -e "exact\t$n\tdxil/$n.dxil\tinputs/$cls.bin\t12288\t1"; else echo -e "time\t$n\tdxil/$n.dxil\t4480\t256\t7"; fi
  done < g5bgen/jobs.tsv
} > pkgb/d3d12.tsv
{
  echo "# Vulkan side of G5b (HOME-3069)"
  while IFS=$'\t' read -r n cls mode where; do
    if [ $mode = exact ]; then echo -e "exact\t$n\tspv/$n.spv\tinputs/$cls.bin\t12288\t1"; else echo -e "time\t$n\tspv/$n.spv\t4480\t256\t7"; fi
  done < g5bgen/jobs.tsv
} > pkgb/vk.tsv
cp pkg/costprobe_vk.exe pkg/costprobe_d3d12.exe pkgb/
./costprobe_vk pkgb/vk.tsv /tmp/h3069_lvp_b --device 0 > /dev/null 2>&1 && echo lvp-ok || echo lvp-fail
grep -c . pkgb/d3d12.tsv pkgb/vk.tsv
