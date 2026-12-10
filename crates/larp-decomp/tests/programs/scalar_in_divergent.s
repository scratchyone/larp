; a scalar op inside a divergent if: the console's wave runs it for every lane when any
; lane enters, so lanes outside the if see the new s4 after the join
s_mov_b32 s4, 5
v_cmp_gt_u32 vcc_lo, 3, v1
s_and_saveexec_b32 s2, vcc_lo
s_cbranch_execz 2
s_add_u32 s4, s4, 7
v_mov_b32 v3, 1
s_or_b32 exec_lo, exec_lo, s2
v_mov_b32 v2, s4
buffer_store_dword v2, v0, s[8:11], 0 offen
s_endpgm
