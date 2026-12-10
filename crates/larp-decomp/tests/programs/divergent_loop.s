; a per-lane loop: each lane halves v0 until it is below 1.0 (lanes leave EXEC when done)
s_mov_b32 s3, exec_lo
v_mul_f32 v0, 0.5, v0
v_cmp_gt_f32 vcc_lo, 1.0, v0
s_andn2_b32 exec_lo, exec_lo, vcc_lo
s_cbranch_execnz -4
s_mov_b32 exec_lo, s3
buffer_store_dword v0, v1, s[4:7], 0 offen
s_endpgm
