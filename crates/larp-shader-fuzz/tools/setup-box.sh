#!/bin/bash
# One-time setup of an Ubuntu 24.04 box for tools/diff-revs.sh (about 5 minutes on 4 vCPUs).
#   setup-box.sh <dir>   -> prints the env lines diff-revs.sh needs
# Installs Wine, mingw-w64 and the Rust windows-gnu target; downloads vkd3d-proton and DXC for
# Linux; builds Mesa's lavapipe with tools/lavapipe-wide-waves.patch.
#
# Why the patch: stock lavapipe reports compute subgroups of LP_NATIVE_VECTOR_WIDTH / 32 lanes
# (8 with AVX2), so a translation that declares WaveSize(32) cannot run. With
# LP_NATIVE_VECTOR_WIDTH=1024 it reports 32 but llvmpipe still builds compute shaders 16 lanes
# wide (lp_state_cs.c caps cs_type.length at 16): lanes 16-31 of every wave silently do nothing.
# The patch lifts the 16-lane caps (compute, texture functions) to 64 and LP_MAX_VECTOR_WIDTH
# to 1024, so waves of 32 (LP_NATIVE_VECTOR_WIDTH=1024) run whole. Measured: 2048 crashes
# lavapipe on generated programs with buffer atomics, and raising LP_MIN_VECTOR_ALIGN breaks texel
# fetches, so neither is done. tools/check_wave32.py checks it.
set -euo pipefail
d=$(mkdir -p "$1" && cd "$1" && pwd); here=$(cd "$(dirname "$0")" && pwd)
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq wine64 mingw-w64 mesa-vulkan-drivers vulkan-tools \
  ninja-build bison flex glslang-tools llvm-20-dev libclang-20-dev libelf-dev libexpat1-dev libzstd-dev \
  libdrm-dev libudev-dev pkg-config libx11-dev libxext-dev libxcb1-dev libx11-xcb-dev libxcb-dri3-dev \
  libxcb-present-dev libxshmfence-dev libxrandr-dev llvm-18 bc zstd python3-venv >/dev/null
rustup target add x86_64-pc-windows-gnu >/dev/null
cd "$d"
[ -d vkd3d-proton-3.2 ] || curl -sL https://github.com/HansKristian-Work/vkd3d-proton/releases/download/v3.2/vkd3d-proton-3.2.tar.zst | tar --zstd -x
[ -d dxc ] || { mkdir dxc && curl -sL https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/linux_dxc_2026_11_25.x86_x64.tar.gz | tar xz -C dxc; }
[ -d venv ] || { python3 -m venv venv && venv/bin/pip -q install meson mako pyyaml ply packaging; }
if [ ! -f mesa-inst/share/vulkan/icd.d/lvp_icd.x86_64.json ]; then
  [ -d mesa ] || git clone -q --depth 1 -b mesa-25.2.8 https://gitlab.freedesktop.org/mesa/mesa.git mesa
  git -C mesa apply "$here/lavapipe-wide-waves.patch"
  (cd mesa && PATH=$d/venv/bin:$PATH meson setup build -Dbuildtype=release -Dvulkan-drivers=swrast -Dgallium-drivers=llvmpipe \
    -Dplatforms=x11 -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
    -Dllvm=enabled -Dshared-llvm=enabled -Dvideo-codecs= -Dtools= -Dprefix="$d/mesa-inst" >/dev/null \
    && PATH=$d/venv/bin:$PATH ninja -C build install >/dev/null)
fi
echo "export VKD3D=$d/vkd3d-proton-3.2 DXC=$d/dxc LVP_ICD=$d/mesa-inst/share/vulkan/icd.d/lvp_icd.x86_64.json PATH=/usr/lib/llvm-18/bin:\$PATH"
