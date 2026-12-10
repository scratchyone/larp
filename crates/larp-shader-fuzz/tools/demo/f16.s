.include "prologue.inc"
  v_cvt_pkrtz_f16_f32 v4, v2, v3
  v_cvt_f32_f16 v5, v2
  v_cvt_f16_f32 v6, v3
  v_pk_add_f16 v7, v2, v3
  v_pk_mul_f16 v9, v2, v8
  v_pk_max_f16 v11, v3, v8
  v_add_f16 v12, v2, v3
  v_pk_fma_f16 v13, v2, v3, v8
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v5, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v6, v10, s[8:11], 0 offen offset:512
  buffer_store_dword v7, v10, s[8:11], 0 offen offset:768
  buffer_store_dword v9, v10, s[8:11], 0 offen offset:1024
  buffer_store_dword v11, v10, s[8:11], 0 offen offset:1280
  buffer_store_dword v12, v10, s[8:11], 0 offen offset:1536
  buffer_store_dword v13, v10, s[8:11], 0 offen offset:1792
  s_endpgm
