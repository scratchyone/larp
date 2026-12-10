.include "prologue.inc"
  v_mad_u32_u24 v4, v2, v3, s2
  v_bfe_u32 v5, v2, v3, 5
  v_cvt_f32_u32 v6, v2
  v_cvt_u32_f32 v7, v3
  v_cvt_i32_f32 v9, v8
  v_mul_hi_u32 v11, v2, v3
  v_ashrrev_i32 v12, v3, v2
  v_bfi_b32 v13, v2, v3, v8
  v_ffbh_u32 v14, v2
  v_bcnt_u32_b32 v15, v3, s5
  v_add_co_u32 v16, vcc_lo, v2, v3
  v_add_co_ci_u32 v17, vcc_lo, v8, s3, vcc_lo
  v_cvt_f32_ubyte1 v18, v8
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v5, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v6, v10, s[8:11], 0 offen offset:512
  buffer_store_dword v7, v10, s[8:11], 0 offen offset:768
  buffer_store_dword v9, v10, s[8:11], 0 offen offset:1024
  buffer_store_dword v11, v10, s[8:11], 0 offen offset:1280
  buffer_store_dword v12, v10, s[8:11], 0 offen offset:1536
  buffer_store_dword v13, v10, s[8:11], 0 offen offset:1792
  buffer_store_dword v14, v10, s[8:11], 0 offen offset:2048
  buffer_store_dword v15, v10, s[8:11], 0 offen offset:2304
  buffer_store_dword v16, v10, s[8:11], 0 offen offset:2560
  buffer_store_dword v17, v10, s[8:11], 0 offen offset:2816
  buffer_store_dword v18, v10, s[8:11], 0 offen offset:3072
  s_endpgm
