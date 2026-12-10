.include "prologue.inc"
// SRV table entry 2 (byte 64): a 2D image; its size by image_get_resinfo.
  s_load_dwordx8 s[40:47], s[18:19], 0x40
  s_waitcnt lgkmcnt(0)
  v_mov_b32 v5, 0
  image_get_resinfo v[12:15], v5, s[40:47] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
  s_waitcnt vmcnt(0)
  buffer_store_dword v12, v10, s[8:11], 0 offen
  buffer_store_dword v13, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v15, v10, s[8:11], 0 offen offset:512
  s_endpgm
