.include "prologue.inc"
// UAV table entry 1 (byte 32): typed buffer; entry 2 (byte 64): 2D image (8-dword descriptor).
// SRV table entry 1 (byte 32): typed buffer; entry 2 (byte 64): 2D image.
  s_load_dwordx4 s[24:27], s[16:17], 0x20
  s_load_dwordx8 s[32:39], s[16:17], 0x40
  s_load_dwordx4 s[28:31], s[18:19], 0x20
  s_load_dwordx8 s[40:47], s[18:19], 0x40
  s_waitcnt lgkmcnt(0)
  v_lshrrev_b32 v16, 2, v10
  buffer_load_format_x v4, v16, s[28:31], 0 idxen
  v_and_b32 v5, 63, v0
  v_mov_b32 v6, s6
  image_load v[12:15], v[5:6], s[40:47] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
  s_waitcnt vmcnt(0)
  v_add_f32 v7, v4, v12
  v_mov_b32 v8, v7
  v_mov_b32 v9, v4
  v_mov_b32 v11, v3
  buffer_store_format_xyzw v[8:11], v16, s[24:27], 0 idxen
  v_mul_f32 v13, v13, v2
  image_store v[12:15], v[5:6], s[32:39] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v12, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v14, v10, s[8:11], 0 offen offset:512
  s_endpgm
