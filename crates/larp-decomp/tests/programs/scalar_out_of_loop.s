; a scalar counter in a per-lane loop, read after it: the wave's count is the last lane's
s_mov_b32 s4, 0
s_mov_b32 s3, exec_lo
v_mul_f32 v0, 0.5, v0
s_add_u32 s4, s4, 1
v_cmp_gt_f32 vcc_lo, 1.0, v0
s_andn2_b32 exec_lo, exec_lo, vcc_lo
s_cbranch_execnz -5
s_mov_b32 exec_lo, s3
v_mov_b32 v2, s4
buffer_store_dword v2, v1, s[4:7], 0 offen
s_endpgm
