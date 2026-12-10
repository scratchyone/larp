.include "prologue.inc"
  v_readfirstlane_b32 s22, v2
  v_mov_b32 v4, s22
  v_cmp_gt_u32 vcc_lo, v2, v3
  s_bcnt1_i32_b32 s23, vcc_lo
  v_mov_b32 v5, s23
  v_mov_b32_dpp v6, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:0
  v_mov_b32_dpp v7, v3 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf
  ds_swizzle_b32 v9, v2 offset:swizzle(SWAP,16)
  v_mbcnt_lo_u32_b32 v11, vcc_lo, 0
  v_readlane_b32 s24, v8, 5
  v_mov_b32 v12, s24
  s_waitcnt lgkmcnt(0)
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v5, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v6, v10, s[8:11], 0 offen offset:512
  buffer_store_dword v7, v10, s[8:11], 0 offen offset:768
  buffer_store_dword v9, v10, s[8:11], 0 offen offset:1024
  buffer_store_dword v11, v10, s[8:11], 0 offen offset:1280
  buffer_store_dword v12, v10, s[8:11], 0 offen offset:1536
  s_endpgm
