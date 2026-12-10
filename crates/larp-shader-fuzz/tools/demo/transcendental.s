.include "prologue.inc"
  v_rcp_f32 v4, v2
  v_rsq_f32 v5, v3
  v_sqrt_f32 v6, v8
  v_exp_f32 v7, v2
  v_log_f32 v9, v3
  v_sin_f32 v11, v8
  v_cos_f32 v12, v2
  v_rcp_iflag_f32 v13, v3
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v5, v10, s[8:11], 0 offen offset:256
  buffer_store_dword v6, v10, s[8:11], 0 offen offset:512
  buffer_store_dword v7, v10, s[8:11], 0 offen offset:768
  buffer_store_dword v9, v10, s[8:11], 0 offen offset:1024
  buffer_store_dword v11, v10, s[8:11], 0 offen offset:1280
  buffer_store_dword v12, v10, s[8:11], 0 offen offset:1536
  buffer_store_dword v13, v10, s[8:11], 0 offen offset:1792
  s_endpgm
