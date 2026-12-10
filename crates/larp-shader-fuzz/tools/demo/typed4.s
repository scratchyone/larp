.include "prologue.inc"
// SRV table entry 3 (byte 96): a four-channel typed buffer.
  s_load_dwordx4 s[28:31], s[18:19], 0x60
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32 v16, 2, v10
  buffer_load_format_xyzw v[12:15], v16, s[28:31], 0 idxen
  s_waitcnt vmcnt(0)
  buffer_store_dword v12, v10, s[8:11], 0 offen
  buffer_store_dword v15, v10, s[8:11], 0 offen offset:256
  s_endpgm
