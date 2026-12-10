; wave32: an EXEC-masked if around math, a store every lane makes
v_cmp_gt_f32 vcc_lo, 0, v0
s_and_saveexec_b32 s2, vcc_lo
s_cbranch_execz 2
v_mul_f32 v1, v0, v0
v_add_f32 v1, 1.0, v1
s_or_b32 exec_lo, exec_lo, s2
buffer_store_dword v1, v0, s[4:7], 0 offen
s_endpgm
