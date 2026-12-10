.include "prologue.inc"
  v_mov_b32 v4, 0
  v_mov_b32 v5, v2
  v_cmp_gt_f32 vcc_lo, v2, v3
  s_and_saveexec_b32 s22, vcc_lo
  s_cbranch_execz .Lskip
  v_sub_f32 v4, v2, v3
  v_and_b32 v6, 15, v8
.Lloop:
  v_add_nc_u32 v5, 0x9e3779b9, v5
  v_xor_b32 v5, v5, v3
  v_subrev_nc_u32 v6, 1, v6
  v_cmp_ne_u32 vcc_lo, 0, v6
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execnz .Lloop
.Lskip:
  s_or_b32 exec_lo, exec_lo, s22
  buffer_store_dword v4, v10, s[8:11], 0 offen
  buffer_store_dword v5, v10, s[8:11], 0 offen offset:256
  s_endpgm
