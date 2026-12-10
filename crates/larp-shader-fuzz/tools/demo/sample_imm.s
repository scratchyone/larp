.include "prologue.inc"
// SRV table entry 2 (byte 64): a 2D-array image, sampled with an immediate (code-constant) sampler.
  s_load_dwordx8 s[40:47], s[18:19], 0x40
  s_mov_b32 s48, 0
  s_mov_b32 s49, 0
  s_mov_b32 s50, 0
  s_mov_b32 s51, 0
  s_waitcnt lgkmcnt(0)
  v_mov_b32 v20, 0.5
  v_mov_b32 v21, 0.25
  v_and_b32 v22, 7, v0
  v_cvt_f32_u32 v22, v22
  image_sample_lz v[16:19], v[20:22], s[40:47], s[48:51] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
  s_waitcnt vmcnt(0)
  buffer_store_dword v16, v10, s[8:11], 0 offen
  buffer_store_dword v19, v10, s[8:11], 0 offen offset:256
  s_endpgm
