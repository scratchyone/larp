; a vertex position and a parameter: only the position's slice is invariant
v_mul_f32 v4, v0, v1
v_add_f32 v5, v4, 1.0
v_mul_f32 v6, v2, v2
exp pos0 v4, v5, v0, v1 done
exp param0 v6, v6, v6, v6
s_endpgm
