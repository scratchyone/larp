#!/bin/sh
# Compile febench's synthetic shaders into build/shaders.inc (16 MS, 1 PS, 16 CS variants).
set -e
cd "$(dirname "$0")"
mkdir -p build
export LD_LIBRARY_PATH=$PWD/dxc/lib
out=build/shaders.inc
echo "struct Blob { const unsigned char* data; size_t size; };" > $out
for kind in ms cs; do
  for i in $(seq 0 15); do
    ./dxc/bin/dxc -nologo -T ${kind}_6_5 -E $kind -DV_PSO=$i -O3 shaders.hlsl -Fo build/${kind}$i.bin >/dev/null
  done
done
./dxc/bin/dxc -nologo -T ps_6_5 -E ps -O3 shaders.hlsl -Fo build/ps.bin >/dev/null
python3 - <<'EOF' >> build/shaders.inc
import os
def arr(name, path):
    b = open(path, 'rb').read()
    print(f"static const unsigned char {name}_data[] = {{{','.join(str(x) for x in b)}}};")
for k in ('ms', 'cs'):
    for i in range(16):
        arr(f"{k}{i}", f"build/{k}{i}.bin")
arr("ps", "build/ps.bin")
for k in ('ms', 'cs'):
    print(f"static const Blob g_{k}[16] = {{" + ",".join(f"{{{k}{i}_data,sizeof({k}{i}_data)}}" for i in range(16)) + "};")
print("static const Blob g_ps = {ps_data, sizeof(ps_data)};")
EOF
x86_64-w64-mingw32-g++ -O2 -std=c++17 -static -IDirectX-Headers/include -Ibuild febench.cpp DirectX-Headers/src/dxguids.cpp -o build/febench.exe -ld3d12 -ldxgi
echo built build/febench.exe
