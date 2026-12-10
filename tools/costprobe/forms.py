"""Expression forms the cost probe measures.

Every form is the body of `uint form(uint a, uint b, ...)`: operands and the
result are raw 32-bit words, `A`, `B`, ... are their float views (bitcasts
cost nothing on the GPU). Forms in one `group` are claimed to be the same
function on every input; the probe checks that bit for bit on the GPU (the
first form of a group is the reference, today's larp encoding where one
exists). A form with `control=True` is a known-inexact positive control: the
exactness check must find a difference for it, or the check is broken.

Forms with `group=None` are cost-only: single operations ("atoms") and
non-equivalent shapes whose cost is still worth knowing.
"""

from dataclasses import dataclass, field


@dataclass
class Form:
    name: str
    arity: int
    body: str
    group: str | None = None
    inputs: str = "f"  # "f": float special values, "u": integer edge values, "h": f16-ish floats
    control: bool = False
    fast: bool = False  # compile without -Gis (dxc's default fast-math flags)
    half: bool = False  # needs -enable-16bit-types
    note: str = ""
    tags: list[str] = field(default_factory=list)


LZ = "(A == 0.0f)"
F: list[Form] = []


def add(*a, **k):
    F.append(Form(*a, **k))


# ---------------------------------------------------------------- legacy multiply
# larp (lower.rs legacy_mul): m = a*b; select((a == 0) || (b == 0), +0, m)
G = "legacy_mul"
add("lmul_larp", 2, "float m = A * B; return U(select(or(A == 0.0f, B == 0.0f), 0.0f, m));", G,
    note="today's larp encoding (lower.rs legacy_mul)")
add("lmul_swap", 2, "float m = B * A; return U(select(or(B == 0.0f, A == 0.0f), 0.0f, m));", G,
    note="operand order swapped")
add("lmul_2sel", 2, "float m = A * B; return U(select(B == 0.0f, 0.0f, select(A == 0.0f, 0.0f, m)));", G,
    note="two selects, no or")
add("lmul_inv", 2, "float m = A * B; return U(select(and(A != 0.0f, B != 0.0f), m, 0.0f));", G,
    note="inverted condition (une/and)")
add("lmul_fmin", 2, "float m = A * B; return U(select(min(abs(A), abs(B)) == 0.0f, 0.0f, m));", G,
    note="fmin(|a|,|b|) == 0")
add("lmul_ibits", 2, "float m = A * B; return U(select(or((a << 1) == 0u, (b << 1) == 0u), 0.0f, m));", G,
    note="zero test on the bits: differs from the float compare for denormal inputs if the host flushes them")
add("lmul_ibits_min", 2, "float m = A * B; return U(select(min(a << 1, b << 1) == 0u, 0.0f, m));", G,
    note="umin of the shifted bits")
add("lmul_ibits_mix", 2, "float m = A * B; return U(select(or((a << 1) == 0u, (b & 0x7fffffffu) == 0u), 0.0f, m));", G,
    note="mixed bit tests (shl / and-mask)")
add("lmul_mask", 2, "float m = A * B; return U(m) & select(or(A == 0.0f, B == 0.0f), 0u, 0xffffffffu);", G,
    note="and with a sign-extended mask instead of a select")
add("lmul_fast", 2, "float m = A * B; return U(select(or(A == 0.0f, B == 0.0f), 0.0f, m));", G, fast=True,
    note="larp form with dxc's default fast-math flags (larp emits none)")
add("lmul_selop_bad", 2, "return U(A * select(or(A == 0.0f, B == 0.0f), 0.0f, B));", G, control=True,
    note="CONTROL: zeroing one operand gives -0 for a=-0 and NaN for a=inf,b=0")
add("lmul_noguard_bad", 2, "return U(A * B);", G, control=True,
    note="CONTROL: the plain product (0*inf = NaN, -0 results)")

# legacy multiply by a constant (HOME-3147, LARP_LMUL_KFMA): larp's clean-up leaves
# select(a == 0, +0, a*k) for a normal constant k; for |k| >= 1 the claim is that
# mad(a, k, +0) and a*k + 0 are the same function, fused or not (proof: rdna2-sem
# examples/lmul_kfma.rs). k = 0.5 is the |k| < 1 case, where only a fused mad is exact.
for kn, kv in [("2", "2.0f"), ("m3", "-3.0f"), ("1p5", "1.5f"), ("big", "65536.0f"), ("h", "0.5f")]:
    G = f"legacy_mul_k{kn}"
    add(f"lmulk{kn}_larp", 1, f"float m = A * {kv}; return U(select(A == 0.0f, 0.0f, m));", G,
        note=f"larp after clean-up, k = {kv}")
    add(f"lmulk{kn}_mad", 1, f"return U(mad(A, {kv}, 0.0f));", G,
        note="dx.op.FMad(a, k, +0): the LARP_LMUL_KFMA form")
    add(f"lmulk{kn}_add", 1, f"return U(A * {kv} + 0.0f);", G,
        note="unfused a*k + 0 (inexact for |k| < 1 on a flushing host)" if kn == "h" else "unfused a*k + 0")
    add(f"lmulk{kn}_plain_bad", 1, f"return U(A * {kv});", G, control=True,
        note="CONTROL: the plain product (-0 for a = -0)")

# legacy mad: larp lowers v_mad_legacy / v_mac_legacy as legacy_mul then fadd
G = "legacy_mad"
add("lmad_larp", 3, "float m = A * B; float l = select(or(A == 0.0f, B == 0.0f), 0.0f, m); return U(l + C);", G,
    note="today's larp encoding: legacy_mul + fadd")
add("lmad_addfirst", 3, "float m = A * B; float l = select(or(A == 0.0f, B == 0.0f), 0.0f, m); return U(C + l);", G,
    note="fadd operands swapped")
add("lmad_selsum", 3, "float m = A * B; return U(select(or(A == 0.0f, B == 0.0f), C + 0.0f, m + C));", G,
    note="select between the two sums (C+0 keeps -0 -> +0)")
add("lmad_mad1", 3, "float m = A * B; float l = select(or(A == 0.0f, B == 0.0f), 0.0f, m); return U(mad(l, 1.0f, C) );", G,
    note="mad(l,1,c): exact (l*1 is exact) but lets the driver fuse")
add("lmad_fmad", 3, "return U(select(or(A == 0.0f, B == 0.0f), C + 0.0f, mad(A, B, C)));", G,
    note="dx.op.FMad of the product: differs from the reference only where the driver fuses (single rounding)")

# legacy dp3: v_mul_legacy then two v_mac_legacy, as larp lowers it
G = "legacy_dp3"
LM = "select(or({0} == 0.0f, {1} == 0.0f), 0.0f, {0} * {1})"
add("ldp3_larp", 6,
    f"float s = {LM.format('A','D')}; s = {LM.format('B','E')} + s; s = {LM.format('C','F')} + s; return U(s);", G,
    note="larp: legacy mul, then legacy mul + acc twice")
add("ldp3_swapadd", 6,
    f"float s = {LM.format('A','D')}; s = s + {LM.format('B','E')}; s = s + {LM.format('C','F')}; return U(s);", G,
    note="acc + m instead of m + acc")
add("ldp3_plain", 6, "return U(A * D + B * E + C * F);", None, note="cost only: unguarded dp3, mul/add")
add("ldp3_dot", 6, "return U(dot(float3(A, B, C), float3(D, E, F)));", None, note="cost only: dx.op.Dot3")

# ---------------------------------------------------------------- integer address arithmetic
G = "addr_shl"
add("addr_shl_add", 3, "return a + (b << 4) + c;", G, "u", note="base + (i<<4) + off")
add("addr_reassoc", 3, "return (b << 4) + (a + c);", G, "u", note="(i<<4) + (base+off)")
add("addr_mul16", 3, "return a + b * 16u + c;", G, "u", note="i*16 (dxc canonicalises to shl?)")
G = "addr_imad12"
add("addr_imad12", 3, "return a + b * 12u + c;", G, "u", note="non-pow2 stride: IMAD")
add("addr_shl12", 3, "return a + (b << 3) + (b << 2) + c;", G, "u", note="stride 12 as two shifts")
G = "addr_mask"
add("addr_maskshl", 3, "return a + ((b & 0xffffu) << 2) + c;", G, "u", note="masked index (u16) << 2")
add("addr_maskshl2", 3, "return a + ((b << 2) & 0x3fffcu) + c;", G, "u", note="shift then mask")
add("addr_mul24", 3, "return (a & 0xffffffu) * (b & 0xffffffu) + c;", None, "u",
    note="cost only: v_mad_u32_u24 emulation (masks + imad)")
add("addr_mul32", 3, "return a * b + c;", None, "u", note="cost only: 32-bit imad")
add("addr_mulhi", 2, "uint64_t p = (uint64_t)a * (uint64_t)b; return (uint)(p >> 32);", None, "u",
    note="cost only: mul_hi via i64 (larp mul_hi)")

# ---------------------------------------------------------------- bitfields
G = "ubfe_5_7"
add("bfe_shrand", 1, "return (a >> 5) & 0x7fu;", G, "u", note="(x>>5)&0x7f")
add("bfe_shlshr", 1, "return (a << 20) >> 25;", G, "u", note="(x<<20)>>25")
add("bfe_andshr", 1, "return (a & 0xfe0u) >> 5;", G, "u", note="(x&0xfe0)>>5")
G = "ubfe_var"
add("bfev_shrand", 3, "return (a >> (b & 31u)) & ((1u << (c & 31u)) - 1u);", G, "u",
    note="variable offset/width, shift+mask")
add("bfev_shlshr", 3, "uint o = b & 31u; uint w = c & 31u; return w == 0u ? 0u : (a >> o) & (0xffffffffu >> (32u - w));", None, "u",
    note="cost only: alt variable bfe (differs when o+w>32 is not)")
G = "ibfe_5_7"
add("ibfe_shl_ashr", 1, "return (uint)(((int)a << 20) >> 25);", G, "u", note="sign-extending extract")
add("ibfe_and_sext", 1, "uint v = (a >> 5) & 0x7fu; return (uint)(((int)(v << 25)) >> 25);", G, "u",
    note="extract then sign-extend")
G = "bfi_5_7"
add("bfi_andor", 2, "return (a & ~0xfe0u) | ((b << 5) & 0xfe0u);", G, "u", note="(x&~m)|((y<<5)&m)")
add("bfi_xor", 2, "return a ^ ((a ^ (b << 5)) & 0xfe0u);", G, "u", note="x^((x^(y<<5))&m)")
G = "bswap"
add("bswap_shifts", 1, "return (a >> 24) | ((a >> 8) & 0xff00u) | ((a << 8) & 0xff0000u) | (a << 24);", G, "u",
    note="byte swap via shifts (PRMT candidate)")
add("bswap_rot", 1, "uint r = (a >> 16) | (a << 16); return ((r >> 8) & 0x00ff00ffu) | ((r << 8) & 0xff00ff00u);", G, "u",
    note="byte swap via rotate + masks")
G = "bytepack"
add("bpack_or", 2, "return (a & 0xffu) | ((b & 0xffu) << 8) | ((a >> 16 & 0xffu) << 16) | ((b >> 16 & 0xffu) << 24);", G, "u",
    note="byte interleave via and/shift/or")

# ---------------------------------------------------------------- select / compare chains
add("sel_fmin", 2, "return U(select(A < B, A, B));", None, note="cost only: select(a<b,a,b) (not min: NaN)")
add("sel_chain3", 3, "return U(select(A < B, select(B < C, C, B), select(A < C, C, A)));", None,
    note="cost only: nested compare/select")
add("sel_and3", 3, "return U(select(and(and(A < B, B < C), A != C), A, C));", None,
    note="cost only: 3 compares combined with and")
G = "uclamp"
add("uclamp_minmax", 3, "uint lo = min(b, c), hi = max(b, c); return min(max(a, lo), hi);", G, "u",
    note="umin/umax clamp")
add("uclamp_sel", 3, "uint lo = min(b, c), hi = max(b, c); return a < lo ? lo : (a > hi ? hi : a);", G, "u",
    note="select clamp")
G = "fzero_test"
add("fz_fcmp", 2, "return U(select(A == 0.0f, B, A));", G, note="float compare ==0 (denormals as the host compares them)")
add("fz_ibits", 2, "return U(select((a << 1) == 0u, B, A));", G, note="bit test (differs on denormals if compare flushes)")

# ---------------------------------------------------------------- min / max / med3
G = "fmin3"
add("fmin3_nested", 3, "return U(min(min(A, B), C));", G, note="min(min(a,b),c)")
add("fmin3_other", 3, "return U(min(A, min(B, C)));", G, note="min(a,min(b,c)) (equal only if NaN/-0 order agrees)")
G = "fmax3"
add("fmax3_nested", 3, "return U(max(max(A, B), C));", G, note="max(max(a,b),c)")
G = "med3"
add("med3_larp", 3, "return U(max(min(A, B), min(max(A, B), C)));", G, note="larp-style med3 = max(min(a,b), min(max(a,b),c))")
add("med3_alt", 3, "return U(min(max(A, B), max(min(A, B), C)));", G, note="dual form (equal for non-NaN)")
G = "umin3"
add("umin3", 3, "return min(min(a, b), c);", G, "u")
add("imax3", 3, "return (uint)max(max((int)a, (int)b), (int)c);", None, "u", note="cost only")

# ---------------------------------------------------------------- saturate
G = "saturate"
add("sat_intrin", 1, "return U(saturate(A));", G, note="dx.op.Saturate")
add("sat_minmax", 1, "return U(min(max(A, 0.0f), 1.0f));", G, note="fmax then fmin")
add("sat_maxmin", 1, "return U(max(min(A, 1.0f), 0.0f));", G, note="fmin then fmax")
add("sat_clamp", 1, "return U(clamp(A, 0.0f, 1.0f));", G, note="clamp()")
G = "sat_mul"
add("satmul_intrin", 2, "return U(saturate(A * B));", G, note="saturate(a*b): FMUL.SAT?")
add("satmul_minmax", 2, "return U(min(max(A * B, 0.0f), 1.0f));", G, note="min/max of a*b")

# ---------------------------------------------------------------- fabs / fneg modifiers
G = "negabs_mul"
add("nam_ops", 2, "return U(-abs(A) * B);", G, note="-|a|*b with fneg/fabs (modifier candidates)")
add("nam_bits", 2, "return U(asfloat(a | 0x80000000u) * B);", G, note="-|a| via or on the sign bit")
G = "abs"
add("abs_op", 1, "return U(abs(A));", G, note="fabs")
add("abs_bits", 1, "return a & 0x7fffffffu;", G, note="and-mask")
G = "neg"
add("neg_op", 1, "return U(-A);", G, note="fneg (DXIL fsub -0,x)")
add("neg_bits", 1, "return a ^ 0x80000000u;", G, note="xor sign")
G = "sub_abs"
add("subabs_sub", 2, "return U(A - abs(B));", G, note="a-|b|")
add("subabs_addneg", 2, "return U(A + (-abs(B)));", G, note="a+(-|b|)")

# ---------------------------------------------------------------- f16 pack/unpack
G = "f16_pack2"
add("f16pack_legacy", 2, "return f32tof16(A) | (f32tof16(B) << 16);", G, "h",
    note="two LegacyF32ToF16 + shl/or (today's emulation shape)")
add("f16pack_native", 2, "return (uint)asuint16((half)A) | ((uint)asuint16((half)B) << 16);", G, "h", half=True,
    note="native fptrunc (RNE) vs LegacyF32ToF16 (rounding is the driver's): equal only if the driver rounds legacy the same way")
G = "f16_unpack2"
add("f16unpack_legacy", 1, "return U(f16tof32(a & 0xffffu) + f16tof32(a >> 16));", G, "h",
    note="two LegacyF16ToF32 + fadd")
add("f16unpack_native", 1, "return U((float)asfloat16((uint16_t)(a & 0xffffu)) + (float)asfloat16((uint16_t)(a >> 16)));", G, "h",
    half=True, note="native half loads + fpext")
G = "f16_quant"
add("f16q_legacy", 1, "return U(f16tof32(f32tof16(A)));", G, "h", note="round trip via legacy f16")

# ---------------------------------------------------------------- bitcast round trips
G = "bitcast_rt"
add("bc_ffadd", 2, "return U(A + B);", G, note="plain fadd (reference)")
add("bc_rt", 2, "return asuint(asfloat(asuint(asfloat(a))) + asfloat(asuint(B)));", G, note="redundant bitcast pairs")

# ---------------------------------------------------------------- contraction of fmul+fadd (no flags)
G = "contract"
add("c_muladd", 3, "float m = A * B; return U(m + C);", G, note="fmul + fadd, no fast-math flags (larp's v_mac/v_mad lowering)")
add("c_muladd_fast", 3, "float m = A * B; return U(m + C);", G, fast=True, note="same with dxc fast flags")
add("c_mad", 3, "return U(mad(A, B, C));", G, note="dx.op.FMad (driver may fuse)")

# ---------------------------------------------------------------- atoms (cost per op)
A = None
for nm, ar, body, inp, note in [
    ("at_id", 1, "return a;", "u", "identity: arity-1 ring baseline (the xor that mixes one-operand rings)"),
    ("at_fadd", 2, "return U(A + B);", "f", "fadd"),
    ("at_fmul", 2, "return U(A * B);", "f", "fmul"),
    ("at_fmuladd", 3, "return U(A * B + C);", "f", "fmul + fadd, no flags (fusion?)"),
    ("at_mad", 3, "return U(mad(A, B, C));", "f", "dx.op.FMad"),
    ("at_fmin", 2, "return U(min(A, B));", "f", "dx.op.FMin"),
    ("at_fmax", 2, "return U(max(A, B));", "f", "dx.op.FMax"),
    ("at_fmax_abs", 2, "return U(max(A, abs(B)));", "f", "FMNMX with |b|: is the abs free?"),
    ("at_umin_shl", 2, "return min(a, b << 1);", "u", "umin(m, x<<1)"),
    ("at_fcmp_sel", 2, "return U(select(A < B, B, A));", "f", "fcmp + select"),
    ("at_rcp", 1, "return U(1.0f / A);", "f", "fdiv 1/x (precise)"),
    ("at_fdiv", 2, "return U(A / B);", "f", "fdiv (precise)"),
    ("at_sqrt", 1, "return U(sqrt(A));", "f", "dx.op.Sqrt"),
    ("at_rsqrt", 1, "return U(rsqrt(A));", "f", "dx.op.Rsqrt"),
    ("at_exp2", 1, "return U(exp2(A));", "f", "dx.op.Exp"),
    ("at_log2", 1, "return U(log2(A));", "f", "dx.op.Log"),
    ("at_sin", 1, "return U(sin(A));", "f", "dx.op.Sin"),
    ("at_frac", 1, "return U(frac(A));", "f", "dx.op.Frc"),
    ("at_floor", 1, "return U(floor(A));", "f", "dx.op.Round_ni"),
    ("at_f2i", 1, "return (uint)(int)A;", "f", "fptosi"),
    ("at_i2f", 1, "return U((float)(int)a);", "u", "sitofp"),
    ("at_iadd", 2, "return a + b;", "u", "add"),
    ("at_imul", 2, "return a * b;", "u", "mul"),
    ("at_shl", 2, "return a << (b & 31u);", "u", "shl (masked amount)"),
    ("at_shlk", 1, "return a << 7;", "u", "shl constant"),
    ("at_and", 2, "return a & b;", "u", "and"),
    ("at_xor3", 3, "return a ^ b ^ c;", "u", "two xors (LOP3?)"),
    ("at_lop3", 3, "return (a & b) | (~a & c);", "u", "bit select (LOP3?)"),
    ("at_umin", 2, "return min(a, b);", "u", "umin"),
    ("at_isel", 3, "return a < b ? c : a;", "u", "icmp + select"),
    ("at_popc", 1, "return countbits(a);", "u", "countbits"),
    ("at_firstbit", 1, "return firstbithigh(a);", "u", "firstbithigh"),
    ("at_rev", 1, "return reversebits(a);", "u", "reversebits"),
    ("at_f32tof16", 1, "return f32tof16(A);", "h", "LegacyF32ToF16"),
    ("at_f16tof32", 1, "return U(f16tof32(a));", "h", "LegacyF16ToF32"),
]:
    add(nm, ar, body, None, inp, note=note, tags=["atom"])

assert len({f.name for f in F}) == len(F)
