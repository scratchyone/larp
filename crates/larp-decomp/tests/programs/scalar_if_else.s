; scalars written in both arms of a divergent if/else: the wave runs both arms in code
; order, so every lane sees the else arm's value when any lane takes it
s_mov_b32 s4, 5
v_cmp_lt_u32 vcc_lo, v1, 3
s_and_saveexec_b32 s2, vcc_lo
s_xor_b32 s2, exec_lo, s2
s_cbranch_execz 2
s_add_u32 s4, s4, 7
v_mov_b32 v3, 1.0
s_andn2_saveexec_b32 s2, s2
s_cbranch_execz 2
s_mul_i32 s4, s4, 3
v_mov_b32 v3, 2.0
s_or_b32 exec_lo, exec_lo, s2
v_add_nc_u32 v2, s4, v3
buffer_store_dword v2, v0, s[8:11], 0 offen
s_endpgm
