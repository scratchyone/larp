; a scalar counted loop: s1 from 0 to s0, v1 accumulates
s_mov_b32 s1, 0
v_mov_b32 v1, 0
v_add_nc_u32 v1, s1, v1
s_add_u32 s1, s1, 1
s_cmp_lt_u32 s1, s0
s_cbranch_scc1 -4
buffer_store_dword v1, v0, s[4:7], 0 offen
s_endpgm
