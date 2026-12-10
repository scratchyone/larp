#!/bin/sh
# Regenerates the committed .spv beside each GLSL source (glslang 15).
set -e
cd "$(dirname "$0")"
for f in cs_push.comp vs_tri.vert ps_push.frag; do
  glslangValidator -V --target-env vulkan1.3 -o "${f%.*}.spv" "$f"
  spirv-val --target-env vulkan1.3 "${f%.*}.spv"
done
