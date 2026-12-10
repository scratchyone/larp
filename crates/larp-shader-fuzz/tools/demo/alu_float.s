.include "prologue.inc"
  v_mul_legacy_f32 v4, v2, v3
  v_max_f32 v5, v2, v3
  v_min_f32 v6, v2, s2
  v_med3_f32 v7, v2, v3, s3
  v_fma_f32 v9, v2, v3, v8
  v_add_f32 v11, -v2, |v3|
  v_mul_f32 v12, v2, v3 clamp
  v_cmp_class_f32 vcc_lo, v2, s4
  v_cndmask_b32 v13, v3, v8, vcc_lo
  v_fract_f32 v14, v2
  v_trunc_f32 v15, v2
  v_floor_f32 v16, v3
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
  s_endpgm
