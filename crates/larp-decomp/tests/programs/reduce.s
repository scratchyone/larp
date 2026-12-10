; a wave reduction: DPP row shifts, a cross-row permute, and a readfirstlane under a
; partial EXEC
v_or_b32_dpp v1, v1, v1 row_shr:1 row_mask:0xf bank_mask:0xf
v_max_u32_dpp v1, v1, v1 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:0
v_permlanex16_b32 v2, v1, -1, -1
v_add_nc_u32 v2, v2, v1
v_cmp_gt_u32 vcc_lo, 5, v0
s_and_saveexec_b32 s2, vcc_lo
v_readfirstlane_b32 s3, v2
s_mov_b32 exec_lo, s2
v_mov_b32 v3, s3
buffer_store_dword v3, v0, s[8:11], 0 offen
s_endpgm
