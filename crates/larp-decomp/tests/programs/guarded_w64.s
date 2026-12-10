; wave64: a store and a load under a partial EXEC without a branch around them
v_cmp_lt_u32 vcc, v0, s0
s_and_saveexec_b64 s[2:3], vcc
buffer_load_dword v1, v0, s[4:7], 0 offen
buffer_store_dword v1, v0, s[8:11], 0 offen
s_mov_b64 exec, s[2:3]
v_add_nc_u32 v1, 1, v1
buffer_store_dword v1, v0, s[8:11], 0 offen offset:4
s_endpgm
