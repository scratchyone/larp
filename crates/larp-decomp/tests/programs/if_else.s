v_cmp_lt_i32 vcc_lo, v0, s0
s_and_saveexec_b32 s2, vcc_lo
s_xor_b32 s2, exec_lo, s2
s_cbranch_execz 1
v_mov_b32 v1, 1.0
s_andn2_saveexec_b32 s2, s2
s_cbranch_execz 1
v_mov_b32 v1, 2.0
s_or_b32 exec_lo, exec_lo, s2
buffer_store_dword v1, v0, s[4:7], 0 offen
s_endpgm
