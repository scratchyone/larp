| op | form | cases | match | host-defined | NaN payload | approx | unexplained | needs f32 FTZ | dx.ops | note |
|---|---|---|---|---|---|---|---|---|---|---|
| v_cvt_f32_f64 | e32 w32 | 20036 | 20035 | 0 | 1 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e32 w32: 0.2s
| v_cvt_f32_f64 | e64 w32 | 20036 | 20035 | 0 | 1 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32: 0.2s
| v_cvt_f32_f64 | e32 w64 | 20036 | 20035 | 0 | 1 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e32 w64: 0.2s
| v_cvt_f32_f64 | e64 w64 | 20036 | 20035 | 0 | 1 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w64: 0.2s

### v_cvt_f32_f64 e32 w32 (v_cvt_f32_f64 v8, v[1:2]; s_endpgm)
- NanPayload: 1
  - NanPayload src [fff730e0790d2685]: want d 0xffb98703 sd -, got d 0xfff98703 sd -

### v_cvt_f32_f64 e64 w32 (v_cvt_f32_f64 v8, v[1:2]; s_endpgm)
- NanPayload: 1
  - NanPayload src [fff730e0790d2685]: want d 0xffb98703 sd -, got d 0xfff98703 sd -

### v_cvt_f32_f64 e32 w64 (v_cvt_f32_f64 v8, v[1:2]; s_endpgm)
- NanPayload: 1
  - NanPayload src [fff730e0790d2685]: want d 0xffb98703 sd -, got d 0xfff98703 sd -

### v_cvt_f32_f64 e64 w64 (v_cvt_f32_f64 v8, v[1:2]; s_endpgm)
- NanPayload: 1
  - NanPayload src [fff730e0790d2685]: want d 0xffb98703 sd -, got d 0xfff98703 sd -

