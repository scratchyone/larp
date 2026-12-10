#!/usr/bin/env bash
# Fetch the pinned dxil-spirv (MIT, the DXIL -> SPIR-V converter vkd3d-proton
# uses) with its submodules into third_party/dxil-spirv. Not committed.
set -eu

cd "$(dirname "$0")"
mkdir -p third_party
if [ ! -d third_party/dxil-spirv/.git ]; then
  git clone -q https://github.com/HansKristian-Work/dxil-spirv.git third_party/dxil-spirv
fi
cd third_party/dxil-spirv
git fetch -q origin
git checkout -q "${DXIL_SPIRV_REV:-7ce4a2d2aae92fd4a078c10a59178bafa0668af0}"
git submodule update --init --recursive -q
git log -1 --format='dxil-spirv %h %cd'
