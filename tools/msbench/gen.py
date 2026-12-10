#!/usr/bin/env python3
"""Generate the synthetic HLSL programs for the MS vs VS-split microbench, compile them with dxc,
and emit shaders.inc (embedded DXIL blobs). Synthetic only: no title data."""
import os, subprocess, sys, re

HERE = os.path.dirname(os.path.abspath(__file__))
DXC = os.path.join(HERE, "dxc/bin/dxc")
OUT = os.path.join(HERE, "build/shaders")
os.makedirs(OUT, exist_ok=True)

KS = [16, 32, 60, 68]
WS = {"light": 0, "heavy": 80}   # heavy: 80 rounds x 8 lanes x (mul,mad,frc) ~ 1.9k DXIL ops/vertex

COMMON = r"""
cbuffer RC : register(b0) { uint g_first; uint g_oneBits; float g_sx; float g_sy; uint g_pad0; uint g_pad1; uint g_pad2; uint g_pad3; };
StructuredBuffer<uint4> g_hdr : register(t0);
StructuredBuffer<uint>  g_prim : register(t1);
"""

def rows(k):
    r, n = [], k
    while n > 0:
        r.append(min(4, n)); n -= 4
    return r

def vtype(n, f16):
    b = "float16_t" if f16 else "float"
    return b if n == 1 else f"{b}{n}"

def out_struct(k, f16):
    s = "struct VOut {\n  float4 pos : SV_Position;\n"
    for i, n in enumerate(rows(k)):
        s += f"  {vtype(n, f16)} a{i} : A{i};\n"
    return s + "};\n"

def vertex_fn(k, w, twin, f16):
    """Computes VOut for global grid vertex (gx, gy). Identical source for MS and VS."""
    C = [0.1031, 0.1137, 0.1279, 0.1423, 0.1571, 0.1723, 0.1877, 0.2039]
    D = [0.0731, 0.0829, 0.0917, 0.1013, 0.1103, 0.1201, 0.1307, 0.1409]
    s = "VOut vtx(uint gx, uint gy) {\n  VOut o;\n  float fx = (float)gx, fy = (float)gy;\n"
    s += "  float z = mad(frac(mad(fx, 0.013, fy * 0.029)), 0.5, 0.25);\n"
    s += "  o.pos = float4(mad(fx, g_sx, -1.0), mad(fy, -g_sy, 1.0), z, 1.0);\n"
    for i in range(8):
        s += f"  float s{i} = frac(mad(fx, {C[i]}, fy * {D[i]}));\n"
    for r in range(w):
        for i in range(8):
            a = 1.0 + 0.0137 * ((r * 8 + i) % 29)
            b = 0.25 + 0.0113 * ((r * 5 + i) % 31)
            s += f"  s{i} = frac(mad(s{i}, {a:.4f}, s{(i+1)%8} * {b:.4f}));\n"
    if twin:
        s += "  s0 *= asfloat(g_oneBits);\n"
    vals = []
    for j in range(k):
        vals.append(f"frac(mad(s{j%8}, {0.618*(j+1):.4f}, s{(j*3+1)%8}))")
    idx = 0
    for i, n in enumerate(rows(k)):
        comps = ", ".join(vals[idx:idx+n]); idx += n
        if f16:
            s += f"  o.a{i} = ({vtype(n, True)})({vtype(n, False)}({comps}));\n" if n > 1 else f"  o.a{i} = (float16_t)({comps});\n"
        else:
            s += f"  o.a{i} = {vtype(n, False)}({comps});\n" if n > 1 else f"  o.a{i} = {comps};\n"
    return s + "  return o;\n}\n"

def ms_src(k, w, twin, f16, L):
    s = COMMON + out_struct(k, f16) + vertex_fn(k, w, twin, f16)
    s += f"""
[outputtopology("triangle")]
[numthreads({L}, 1, 1)]
void main(uint lane : SV_GroupThreadID, uint gid : SV_GroupID,
          out vertices VOut verts[{L}], out indices uint3 tris[{L}]) {{
  uint g = g_first + gid;
  uint4 h = g_hdr[g];
  SetMeshOutputCounts(h.z, h.w);
  if (lane < h.z) verts[lane] = vtx(h.x + (lane >> 1), h.y + (lane & 1));
  if (lane < h.w) {{
    uint p = g_prim[g * {L} + lane];
    tris[lane] = uint3(p & 127, (p >> 7) & 127, (p >> 14) & 127);
  }}
}}
"""
    return s

def vs_src(k, w, twin):
    s = COMMON + out_struct(k, False) + vertex_fn(k, w, twin, False)
    s += """
VOut main(uint vid : SV_VertexID) {
  uint g = vid >> 7, lane = vid & 127;
  uint4 h = g_hdr[g];
  return vtx(h.x + (lane >> 1), h.y + (lane & 1));
}
"""
    return s

def ps_src(k, twin, f16):
    s = out_struct(k, f16) + "cbuffer RC : register(b0) { uint g_first; uint g_oneBits; float g_sx; float g_sy; uint g_pad0; uint g_pad1; uint g_pad2; uint g_pad3; };\n"
    s += "uint main(VOut i) : SV_Target {\n  float sum = 0.0;\n"
    for r, n in enumerate(rows(k)):
        wv = ", ".join(f"{0.5 + 0.03125*((r*4+c)%17):.5f}" for c in range(n))
        if n == 1:
            s += f"  sum = mad((float)i.a{r}, {wv}, sum);\n"
        else:
            s += f"  sum += dot(({vtype(n, False)})i.a{r}, {vtype(n, False)}({wv}));\n"
    if twin:
        s += "  sum *= asfloat(g_oneBits);\n"
    return s + "  return asuint(sum);\n}\n"

CS_SRC = COMMON + r"""
RWByteAddressBuffer g_ib : register(u0);
[numthreads(128, 1, 1)]
void main(uint lane : SV_GroupThreadID, uint gid : SV_GroupID) {
  uint g = g_first + gid;
  uint4 h = g_hdr[g];
  uint base = g * 128;
  uint3 t = uint3(base, base, base);
  if (lane < h.w) {
    uint p = g_prim[g * 128 + lane];
    t = base + uint3(p & 127, (p >> 7) & 127, (p >> 14) & 127);
  }
  g_ib.Store3((g * 128 + lane) * 12, t);
}
"""

def compile(name, src, profile, f16=False, gis=False):
    hp = os.path.join(OUT, name + ".hlsl"); op = os.path.join(OUT, name + ".dxil")
    open(hp, "w").write(src)
    args = [DXC, "-T", profile, "-E", "main", "-O3", "-HV", "2021", hp, "-Fo", op]
    if f16:
        args.append("-enable-16bit-types")
    if gis:
        args.append("-Gis")
    r = subprocess.run(args, capture_output=True, text=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(HERE, "dxc/lib")))
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        err = [l for l in msg if "error" in l.lower()][:2]
        return None, " | ".join(err)[:300]
    return op, None

def count_ops(op):
    r = subprocess.run([DXC, "-dumpbin", op], capture_output=True, text=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(HERE, "dxc/lib")))
    body = r.stdout.split("define void @main()", 1)[-1]
    return sum(1 for l in body.splitlines() if re.match(r"\s+(%\S+ = )?(call|f|add|mul|sub|and|or|lshr|shl|icmp|select|zext|trunc|sitofp|uitofp|fptrunc|fpext|extractvalue|xor)", l))

ZF_MODES = {"madheavy": ("mad", 80), "gisheavy": ("gis", 80), "madlight": ("mad", 4), "gislight": ("gis", 4)}
ZF_KS = [16, 60]

def vertex_fn_pos(k, op, w):
    """Position depends on the ALU chain. op=mad: mad() -> dx.op.FMad; op=gis: a*b+c as fmul+fadd (compiled with -Gis)."""
    def OP(a, b, c):
        return f"mad(({a}), {b}, {c})" if op == "mad" else f"(({a}) * {b} + {c})"
    C = [0.1031, 0.1137, 0.1279, 0.1423, 0.1571, 0.1723, 0.1877, 0.2039]
    D = [0.0731, 0.0829, 0.0917, 0.1013, 0.1103, 0.1201, 0.1307, 0.1409]
    s = "VOut vtx(uint gx, uint gy) {\n  VOut o;\n  float fx = (float)gx, fy = (float)gy;\n"
    for i in range(8):
        s += f"  float s{i} = frac({OP('fx', C[i], f'fy * {D[i]}')});\n"
    for r in range(w):
        for i in range(8):
            a = 1.0 + 0.0137 * ((r * 8 + i) % 29)
            b = 0.25 + 0.0113 * ((r * 5 + i) % 31)
            s += f"  s{i} = frac({OP(f's{i}', f'{a:.4f}', f's{(i+1)%8} * {b:.4f}')});\n"
    s += f"  float px = {OP('s0 - 0.5', '0.3', 'fx')}, py = {OP('s1 - 0.5', '0.3', 'fy')};\n"
    s += f"  o.pos = float4({OP('px', 'g_sx', '-1.0')}, {OP('py', '-g_sy', '1.0')}, {OP('s2', '0.5', '0.25')}, 1.0);\n"
    vals = [f"frac({OP(f's{j%8}', f'{0.618*(j+1):.4f}', f's{(j*3+1)%8}')})" for j in range(k)]
    idx = 0
    for i, n in enumerate(rows(k)):
        comps = ", ".join(vals[idx:idx+n]); idx += n
        s += f"  o.a{i} = {vtype(n, False)}({comps});\n" if n > 1 else f"  o.a{i} = {comps};\n"
    return s + "  return o;\n}\n"

def zf_ms(k, op, w, L):
    src = ms_src(k, 0, 0, False, L)
    a = src.index("VOut vtx("); b = src.index("[outputtopology")
    return src[:a] + vertex_fn_pos(k, op, w) + "\n" + src[b:]

def zf_vs(k, op, w):
    src = vs_src(k, 0, 0)
    a = src.index("VOut vtx("); b = src.index("VOut main(")
    return src[:a] + vertex_fn_pos(k, op, w) + "\n" + src[b:]

def ps_mark(k):
    return out_struct(k, False) + "uint main(VOut i) : SV_Target { return 1u; }\n"

BP_MODES = {
  "none": "  uint4 h = g_hdr[g];",
  "rootconst": "  StructuredBuffer<uint4> hb = ResourceDescriptorHeap[g_pad0];\n  uint4 h = hb[g];",
  "table1": "  uint hi = g_tab[g_pad0];\n  StructuredBuffer<uint4> hb = ResourceDescriptorHeap[hi];\n  uint4 h = hb[g];",
  "chain2": "  uint sl = g_tab[g_pad0];\n  uint hi = g_tab[sl >> 4];\n  StructuredBuffer<uint4> hb = ResourceDescriptorHeap[hi];\n  uint4 h = hb[g];",
}

def bp_ms(mode):
    src = ms_src(16, 0, 0, False, 128)
    src = src.replace("StructuredBuffer<uint>  g_prim : register(t1);", "StructuredBuffer<uint>  g_prim : register(t1);\nStructuredBuffer<uint> g_tab : register(t2);")
    assert "  uint4 h = g_hdr[g];" in src
    return src.replace("  uint4 h = g_hdr[g];", BP_MODES[mode])

def main():
    blobs = []  # (name, path)
    errors = []
    def add(name, src, prof, f16=False):
        p, e = compile(name, src, prof, f16)
        if p: blobs.append((name, p))
        else: errors.append((name, e))
    add("cs_index", CS_SRC, "cs_6_5")
    for k in KS:
        k2 = k // 2
        for t in (0, 1):
            tw = "AB"[t]
            add(f"ps_f32_k{k}_{tw}", ps_src(k, t, False), "ps_6_5")
            add(f"ps_f16_k{k}_{tw}", ps_src(k, t, True), "ps_6_5", True)
            add(f"ps_f32_k{k2}_{tw}", ps_src(k2, t, False), "ps_6_5")
        for wn, w in WS.items():
            for t in (0, 1):
                tw = "AB"[t]
                add(f"ms128_f32_k{k}_{wn}_{tw}", ms_src(k, w, t, False, 128), "ms_6_5")
                add(f"ms128_f16_k{k}_{wn}_{tw}", ms_src(k, w, t, True, 128), "ms_6_5", True)
                add(f"ms128_f32_k{k2}_{wn}_{tw}", ms_src(k2, w, t, False, 128), "ms_6_5")
                add(f"ms64_f32_k{k}_{wn}_{tw}", ms_src(k, w, t, False, 64), "ms_6_5")
                add(f"vs_f32_k{k}_{wn}_{tw}", vs_src(k, w, t), "vs_6_5")
                add(f"vs_f32_k{k2}_{wn}_{tw}", vs_src(k2, w, t), "vs_6_5")
    for k in ZF_KS:
        add(f"zf_psmark_k{k}", ps_mark(k), "ps_6_5")
        for mn, (op, w) in ZF_MODES.items():
            gis = True
            for nm, src, prof in ((f"zf_ms128_{mn}_k{k}", zf_ms(k, op, w, 128), "ms_6_5"),
                                  (f"zf_ms64_{mn}_k{k}", zf_ms(k, op, w, 64), "ms_6_5"),
                                  (f"zf_vs_{mn}_k{k}", zf_vs(k, op, w), "vs_6_5")):
                p, e = compile(nm, src, prof, False, gis)
                if p: blobs.append((nm, p))
                else: errors.append((nm, e))
    for m in BP_MODES:
        add(f"bp_ms_{m}", bp_ms(m), "ms_6_6")
    # dedupe names (k2 of 32 == 16 etc.)
    seen, uniq = set(), []
    for n, p in blobs:
        if n not in seen: seen.add(n); uniq.append((n, p))
    with open(os.path.join(HERE, "build/shaders.inc"), "w") as f:
        for i, (n, p) in enumerate(uniq):
            data = open(p, "rb").read()
            f.write(f"static const unsigned char blob_{i}[] = {{" + ",".join(str(b) for b in data) + "};\n")
        f.write("struct Blob { const char* name; const unsigned char* data; size_t size; };\n")
        f.write("static const Blob g_blobs[] = {\n")
        for i, (n, p) in enumerate(uniq):
            f.write(f"  {{\"{n}\", blob_{i}, sizeof(blob_{i})}},\n")
        f.write("};\n")
    print(f"compiled {len(uniq)} blobs, {len(errors)} rejected")
    for n, e in errors:
        print("REJECTED", n, e)
    for n in ("ms128_f32_k60_heavy_A", "vs_f32_k60_heavy_A", "ms128_f32_k60_light_A", "cs_index", "ps_f32_k60_A"):
        p = os.path.join(OUT, n + ".dxil")
        if os.path.exists(p): print("ops", n, count_ops(p))

if __name__ == "__main__":
    main()
