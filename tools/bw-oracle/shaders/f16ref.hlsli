// Literal port of larp-shader emit/lower.rs `f16_bits` (the console's f32 -> f16
// narrowing as today's translator emits it). Integer-only, so it gives the same
// bits on any conforming host.
uint f16_bits(uint x, bool rtz)
{
    uint t = x >> 16;
    uint sign = t & 0x8000u;
    uint a = x & 0x7FFFFFFFu;
    uint rebased = a - 0x38000000u;
    uint normal;
    if (rtz) {
        normal = rebased >> 13;
    } else {
        uint lsb = (rebased >> 13) & 1u;
        uint up = rebased + 0xFFFu + lsb;
        normal = up >> 13;
    }
    uint big = rtz ? 0x7BFFu : 0x7C00u;
    normal = (normal >= 0x7C00u) ? big : normal;
    normal = (a == 0x7F800000u) ? 0x7C00u : normal;
    uint e = a >> 23;
    uint s = 126u - e;
    s = (s > 31u) ? 31u : s;
    uint mant = (a & 0x7FFFFFu) | 0x800000u;
    mant = (e == 0u) ? 0u : mant;
    uint q = mant >> s;
    uint den;
    if (rtz) {
        den = q;
    } else {
        uint s1 = s - 1u;
        uint half_ = (mant >> s1) & 1u;
        uint below = (1u << s1) - 1u;
        uint rest = ((mant & below) != 0u) ? 1u : 0u;
        uint lsb = q & 1u;
        uint tie = rest | lsb;
        uint up = half_ & tie;
        den = q + up;
    }
    uint r = (a < 0x38800000u) ? den : normal;
    uint nan = ((a >> 13) & 0x3FFu) | 0x7E00u;
    r = (a > 0x7F800000u) ? nan : r;
    return r | sign;
}

// The console NaN result (quieted top of the payload), the fix-up a native
// conversion needs where the host's NaN differs.
uint f16_nan(uint x)
{
    uint a = x & 0x7FFFFFFFu;
    return (((a >> 13) & 0x3FFu) | 0x7E00u) | ((x >> 16) & 0x8000u);
}

// Input classes for the mismatch histogram.
uint f16_class(uint x, uint ref_rne)
{
    uint a = x & 0x7FFFFFFFu;
    uint e = a >> 23;
    if (a == 0u) return 0;                 // zero
    if (a > 0x7F800000u) return 6;         // NaN
    if (a == 0x7F800000u) return 5;        // infinity
    if (e == 0u) return 1;                 // f32 denormal
    if (a < 0x38800000u) return 2;         // f16 denormal range
    if ((ref_rne & 0x7FFFu) == 0x7C00u) return 4; // finite overflow (rounds to inf to nearest)
    return 3;                              // f16 normal range
}
