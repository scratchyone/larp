// Shared prologue: s0 UAV table, s1 SRV table, s2..s5 constants, s6 group id x, v0 thread id.
// s[8:11] = UAV view 0, s[12:15] = SRV view 0; v10 = group * 8192 + tid * 4 (each group its own 8 KiB),
// v2, v3, v8 = SRV words at v10, v10 + 256, v10 + 512.
  s_mov_b32 s16, s0
  s_mov_b32 s17, 0
  s_load_dwordx4 s[8:11], s[16:17], 0x0
  s_mov_b32 s18, s1
  s_mov_b32 s19, 0
  s_load_dwordx4 s[12:15], s[18:19], 0x0
  v_lshlrev_b32 v1, 2, v0
  s_lshl_b32 s20, s6, 13
  v_add_nc_u32 v10, s20, v1
  s_waitcnt lgkmcnt(0)
  buffer_load_dword v2, v10, s[12:15], 0 offen
  buffer_load_dword v3, v10, s[12:15], 0 offen offset:256
  buffer_load_dword v8, v10, s[12:15], 0 offen offset:512
  s_waitcnt vmcnt(0)
