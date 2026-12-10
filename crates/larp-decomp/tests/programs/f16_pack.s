v_cvt_pkrtz_f16_f32 v2, v0, v1
v_cvt_f32_f16 v3, v2
v_lshrrev_b32 v4, 16, v2
v_cvt_f32_f16 v4, v4
v_cndmask_b32 v5, v3, v4, vcc_lo
buffer_store_dword v5, v0, s[8:11], 0 offen
s_endpgm
