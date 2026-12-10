#!/bin/sh
# Regenerates the plane composite's binaries beside this script from the HLSL
# in crates/larp-gpu/src/planes.rs (the one source):
#   planes_{vs,ps}.dxbc   Microsoft d3dcompiler_47 D3DCompile, flags 0, as
#                         larp-gpu's host::compile does at run time
#   planes_{vs,ps}.spv    vkd3d-shader translation of that DXBC on larp-rhi's
#                         Vulkan layout (dxbc2spv.c)
#   planes_ps_muladd.spv  the same with Fma split into FMul + FAdd (unfma.py)
#   planes.source.blake3  hash of the HLSL, checked by a unit test
# Needs: wine, FXCRUN (fxcrun.exe, a D3DCompile driver), D3DCOMPILER (Microsoft's
# d3dcompiler_47.dll), DXBC2SPV (dxbc2spv built against vkd3d-shader >= 1.20),
# spirv-val, b3sum or python3 with blake3.
set -e
cd "$(dirname "$0")"
: "${FXCRUN:?fxcrun.exe}" "${D3DCOMPILER:?d3dcompiler_47.dll}" "${DXBC2SPV:?dxbc2spv}"
tmp=$(mktemp -d)
python3 - "$tmp/planes.hlsl" <<'EOF'
import re, sys
s = open("../../larp-gpu/src/planes.rs").read()
open(sys.argv[1], "w", newline="").write(re.search(r'const SOURCE: &str = r#"(.*?)"#;', s, re.S).group(1))
EOF
export WINEDEBUG=-all
wine "$FXCRUN" "$D3DCOMPILER" "$tmp/planes.hlsl" corner vs_5_1 planes_vs.dxbc 2>/dev/null
wine "$FXCRUN" "$D3DCOMPILER" "$tmp/planes.hlsl" texel ps_5_1 planes_ps.dxbc 2>/dev/null
"$DXBC2SPV" planes_vs.dxbc planes_vs.spv
"$DXBC2SPV" planes_ps.dxbc planes_ps.spv
python3 unfma.py planes_ps.spv planes_ps_muladd.spv
for f in planes_vs.spv planes_ps.spv planes_ps_muladd.spv; do spirv-val --target-env vulkan1.3 $f; done
python3 -c "import blake3,sys; print(blake3.blake3(open(sys.argv[1],'rb').read()).hexdigest())" "$tmp/planes.hlsl" > planes.source.blake3 2>/dev/null \
  || b3sum --no-names "$tmp/planes.hlsl" > planes.source.blake3
rm -rf "$tmp"
sha256sum planes_*.dxbc planes_*.spv
