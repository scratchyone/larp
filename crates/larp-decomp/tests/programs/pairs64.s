; 64-bit pairs: f64 math, 64-bit shift, a u64 compare and a mad
v_cvt_f64_f32 v[2:3], v0
v_mul_f64 v[2:3], v[2:3], v[2:3]
v_add_f64 v[2:3], v[2:3], 1.0
v_cvt_f32_f64 v4, v[2:3]
v_lshlrev_b64 v[6:7], 3, v[0:1]
v_mad_u64_u32 v[8:9], s4, v0, v1, v[6:7]
buffer_store_dwordx2 v[8:9], v0, s[8:11], 0 offen
buffer_store_dword v4, v0, s[8:11], 0 offen offset:8
s_endpgm
