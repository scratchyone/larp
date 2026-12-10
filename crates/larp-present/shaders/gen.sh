#!/bin/sh
# Regenerates larp's own pass shaders beside this script from the HLSL in
# larp-gpu (the one source), per row of PASSES below:
#   <name>.dxbc          Microsoft d3dcompiler_47 D3DCompile, flags 0, exactly
#                        as larp-gpu's host::compile does at run time
#   <name>.spv           vkd3d-shader translation of that DXBC on larp-rhi's
#                        bindless Vulkan layout (dxbc2spv.c; register k = slot k)
#   planes_ps_muladd.spv the composite's pixel stage with Fma split (unfma.py)
#   sources.blake3       hash of each HLSL text, checked by a unit test
# Needs: wine, FXCRUN (fxcrun.exe, a D3DCompile driver), D3DCOMPILER (Microsoft's
# d3dcompiler_47.dll), DXBC2SPV (dxbc2spv built against vkd3d-shader >= 1.20
# with vkd3d-srv-ssbo.patch),
# spirv-val, python3 with blake3.
set -e
cd "$(dirname "$0")"
: "${FXCRUN:?fxcrun.exe}" "${D3DCOMPILER:?d3dcompiler_47.dll}" "${DXBC2SPV:?dxbc2spv}"
export WINEDEBUG=-all
tmp=$(mktemp -d)
# name            file         const          entry   target srvs uavs samplers push-bytes
PASSES="
planes_vs         planes.rs    SOURCE         corner  vs_5_1 0    0    0        96
planes_ps         planes.rs    SOURCE         texel   ps_5_1 2    0    1        96
uicolour_cs       uicolour.rs  SOURCE         main    cs_5_1 3    1    0        16
uicolour_merge_cs uicolour.rs  MERGE_SOURCE   main    cs_5_1 3    1    0        32
overlay_vs        overlay.rs   SOURCE         corner  vs_5_1 2    0    0        48
overlay_ps        overlay.rs   SOURCE         shade   ps_5_1 2    0    0        48
nis_sdr_cs        sharpen.rs   nis:0          main    cs_5_1 1    1    1        112
nis_hdr_cs        sharpen.rs   nis:1          main    cs_5_1 1    1    1        112
mvfg_0_cs         mvfg.rs      pass:0         main    cs_5_1 6    10   1        64
mvfg_1_cs         mvfg.rs      pass:1         main    cs_5_1 6    10   1        64
mvfg_2_cs         mvfg.rs      pass:2         main    cs_5_1 6    10   1        64
mvfg_3_cs         mvfg.rs      pass:3         main    cs_5_1 6    10   1        64
mvfg_4_cs         mvfg.rs      pass:4         main    cs_5_1 6    10   1        64
mvfg_5_cs         mvfg.rs      pass:5         main    cs_5_1 6    10   1        64
mvfg_6_cs         mvfg.rs      pass:6         main    cs_5_1 6    10   1        64
mvfg_7_cs         mvfg.rs      pass:7         main    cs_5_1 6    10   1        64
rr_convert_0000_cs rr/convert.rs kinds:0,0,0,0 main cs_5_1 5 4 0 64
rr_convert_0001_cs rr/convert.rs kinds:0,0,0,1 main cs_5_1 5 4 0 64
rr_convert_0002_cs rr/convert.rs kinds:0,0,0,2 main cs_5_1 5 4 0 64
rr_convert_0010_cs rr/convert.rs kinds:0,0,1,0 main cs_5_1 5 4 0 64
rr_convert_0011_cs rr/convert.rs kinds:0,0,1,1 main cs_5_1 5 4 0 64
rr_convert_0012_cs rr/convert.rs kinds:0,0,1,2 main cs_5_1 5 4 0 64
rr_convert_0300_cs rr/convert.rs kinds:0,3,0,0 main cs_5_1 5 4 0 64
rr_convert_0301_cs rr/convert.rs kinds:0,3,0,1 main cs_5_1 5 4 0 64
rr_convert_0302_cs rr/convert.rs kinds:0,3,0,2 main cs_5_1 5 4 0 64
rr_convert_0310_cs rr/convert.rs kinds:0,3,1,0 main cs_5_1 5 4 0 64
rr_convert_0311_cs rr/convert.rs kinds:0,3,1,1 main cs_5_1 5 4 0 64
rr_convert_0312_cs rr/convert.rs kinds:0,3,1,2 main cs_5_1 5 4 0 64
rr_convert_1000_cs rr/convert.rs kinds:1,0,0,0 main cs_5_1 5 4 0 64
rr_convert_1001_cs rr/convert.rs kinds:1,0,0,1 main cs_5_1 5 4 0 64
rr_convert_1002_cs rr/convert.rs kinds:1,0,0,2 main cs_5_1 5 4 0 64
rr_convert_1010_cs rr/convert.rs kinds:1,0,1,0 main cs_5_1 5 4 0 64
rr_convert_1011_cs rr/convert.rs kinds:1,0,1,1 main cs_5_1 5 4 0 64
rr_convert_1012_cs rr/convert.rs kinds:1,0,1,2 main cs_5_1 5 4 0 64
rr_convert_1300_cs rr/convert.rs kinds:1,3,0,0 main cs_5_1 5 4 0 64
rr_convert_1301_cs rr/convert.rs kinds:1,3,0,1 main cs_5_1 5 4 0 64
rr_convert_1302_cs rr/convert.rs kinds:1,3,0,2 main cs_5_1 5 4 0 64
rr_convert_1310_cs rr/convert.rs kinds:1,3,1,0 main cs_5_1 5 4 0 64
rr_convert_1311_cs rr/convert.rs kinds:1,3,1,1 main cs_5_1 5 4 0 64
rr_convert_1312_cs rr/convert.rs kinds:1,3,1,2 main cs_5_1 5 4 0 64
"
: > sources.blake3
echo "$PASSES" | while read -r name file const entry target srvs uavs samplers push; do
  [ -n "$name" ] || continue
  python3 - "../../larp-gpu/src/$file" "$const" "$tmp/$name.hlsl" <<'EOF'
import os, re, sys
s = open(sys.argv[1]).read()
if sys.argv[2].startswith("nis:"):
    # larp-gpu sharpen::source(hdr), the same text (larp-present's test checks the Rust).
    hdr = int(sys.argv[2][4:])
    block = re.search(r"const BLOCK: u32 = (\d+);", s).group(1)
    threads = re.search(r"const THREADS: u32 = (\d+);", s).group(1)
    nis = os.path.join(os.path.dirname(sys.argv[1]), "nis")
    options = (f"#define NIS_SCALER 0\n#define NIS_HDR_MODE {hdr}\n#define NIS_CLAMP_OUTPUT {1 - hdr}\n#define NIS_BLOCK_WIDTH {block}\n"
               f"#define NIS_BLOCK_HEIGHT {block}\n#define NIS_THREAD_GROUP_SIZE {threads}\n")
    main = open(os.path.join(nis, "NIS_Main.hlsl"), newline="").read()
    scaler = open(os.path.join(nis, "NIS_Scaler.h"), newline="").read()
    text = options + main.replace('#include "NIS_Scaler.h"', scaler, 1)
elif sys.argv[2].startswith("kinds:"):
    # larp-gpu rr::convert Kinds::defines() + SOURCE (larp-present's test checks the Rust).
    o, r, g, sp = sys.argv[2][6:].split(",")
    hit_abs = re.search(r"pub\(super\) const HIT_ABS: u32 = (\d+);", s).group(1)
    unwritten = re.search(r"pub\(super\) const UNWRITTEN: f32 = ([0-9.]+);", s).group(1)
    defines = f"#define OCT24 {o}\n#define ROUGH_CHANNEL {r}\n#define GLOSS {g}\n#define SPECULAR {sp}\n#define UNWRITTEN {unwritten}\n#define HIT_ABS {hit_abs}\n"
    text = defines + re.search(r'const SOURCE: &str = r(#*)"(.*?)"\1;', s, re.S).group(2)
elif sys.argv[2].startswith("pass:"):
    # larp-gpu mvfg::compile(pass): format!("#define PASS {pass}\n{SOURCE}"), SOURCE = mvfg.hlsl.
    hlsl = open(os.path.join(os.path.dirname(sys.argv[1]), "mvfg.hlsl"), newline="").read()
    text = f"#define PASS {sys.argv[2][5:]}\n" + hlsl
else:
    text = re.search(r'const ' + sys.argv[2] + r': &str = r(#*)"(.*?)"\1;', s, re.S).group(2)
open(sys.argv[3], "w", newline="").write(text)
EOF
  wine "$FXCRUN" "$D3DCOMPILER" "$tmp/$name.hlsl" "$entry" "$target" "$name.dxbc" 2>/dev/null
  "$DXBC2SPV" "$name.dxbc" "$name.spv" "$srvs" "$uavs" "$samplers" "$push"
  # vkd3d decorates a shared runtime-array type once per buffer view; keep one.
  spirv-opt --skip-validation --remove-duplicates "$name.spv" -o "$name.spv"
  spirv-val --target-env vulkan1.3 "$name.spv"
  printf '%s %s %s\n' "$file" "$const" "$(python3 -c "import blake3,sys; print(blake3.blake3(open(sys.argv[1],'rb').read()).hexdigest())" "$tmp/$name.hlsl")" >> sources.blake3
done
sort -u sources.blake3 -o sources.blake3
python3 unfma.py planes_ps.spv planes_ps_muladd.spv
spirv-val --target-env vulkan1.3 planes_ps_muladd.spv
rm -rf "$tmp"
sha256sum ./*.dxbc ./*.spv
