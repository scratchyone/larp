; uniform values through lanes: readfirstlane, a parked scalar, a scalar load
v_readfirstlane_b32 s0, v0
s_buffer_load_dwordx2 s[2:3], s[8:11], 0x10
v_writelane_b32 v5, s0, 3
v_readlane_b32 s1, v5, 3
s_add_u32 s1, s1, s2
v_mbcnt_lo_u32_b32 v1, -1, 0
v_add_nc_u32 v1, s1, v1
v_mul_legacy_f32 v2, s3, v1
v_med3_f32 v2, v2, 0, 1.0
image_sample v[3:6], v[1:2], s[12:19], s[20:23] dmask:0xf dim:SQ_RSRC_IMG_2D
exp mrt0 v3, v4, v5, v6 done vm
s_endpgm
