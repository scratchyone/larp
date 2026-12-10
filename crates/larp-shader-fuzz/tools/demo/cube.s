.include "prologue.inc"
// SRV table entry 2 (byte 64): a cube image; its size, and a point-sampled read (immediate sampler from SRV entry 3).
  s_load_dwordx8 s[40:47], s[18:19], 0x40
  s_load_dwordx4 s[48:51], s[18:19], 0x60
  s_waitcnt lgkmcnt(0)
  v_mov_b32 v5, 0
  image_get_resinfo v[12:15], v5, s[40:47] dmask:0xf dim:SQ_RSRC_IMG_CUBE unorm
  v_mov_b32 v20, 0.5
  v_mov_b32 v21, 0.25
  v_cvt_f32_u32 v22, v0
  v_and_b32 v22, 3, v0
  v_cvt_f32_u32 v22, v22
  image_sample_lz v[16:19], v[20:22], s[40:47], s[48:51] dmask:0xf dim:SQ_RSRC_IMG_CUBE
  s_waitcnt vmcnt(0)
  buffer_store_dword v12, v10, s[8:11], 0 offen
  buffer_store_dword v14, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v16, v10, s[8:11], 0 offen offset:512
  buffer_store_dword v19, v10, s[8:11], 0 offen offset:768
  s_endpgm
