.include "prologue.inc"
  ds_write_b32 v1, v2
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_xor_b32 v4, 4, v1
  ds_read_b32 v5, v4
  ds_add_rtn_u32 v6, v1, v3
  s_waitcnt lgkmcnt(0)
  buffer_store_dword v5, v10, s[8:11], 0 offen
  buffer_store_dword v6, v10, s[8:11], 0 offen offset:256
  s_endpgm
