; f16 halves: GFX10 16-bit results keep the other half; packed math by op_sel
v_cvt_f16_f32 v2, v0
v_add_f16 v3, v2, v2
v_fma_f16 v4, v2, v3, 1.0 op_sel:[1,0,0,0]
v_pk_fma_f16 v5, v2, v3, v4 op_sel_hi:[1,1,0]
v_pk_mul_f16 v6, v5, v5 neg_lo:[1,0] neg_hi:[0,1]
buffer_store_dwordx2 v[5:6], v0, s[8:11], 0 offen
s_endpgm
