#!/bin/sh
# Linux build: needs dxc (release tarball in ./dxc), DirectX-Headers clone in ./DirectX-Headers, g++-mingw-w64-x86-64.
set -e
cd "$(dirname "$0")"
python3 gen.py
x86_64-w64-mingw32-g++ -O2 -std=c++17 -static -IDirectX-Headers/include msbench.cpp DirectX-Headers/src/dxguids.cpp -o build/msbench.exe -ld3d12 -ldxgi
