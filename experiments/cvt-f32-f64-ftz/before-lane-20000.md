| op | form | cases | match | host-defined | NaN payload | approx | unexplained | needs f32 FTZ | dx.ops | note |
| v_cvt_f32_f64 | e32 w32 | 20036 | 19819 | 0 | 1 | 0 | 216 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
| v_cvt_f32_f64 | e64 w32 | 20036 | 19819 | 0 | 1 | 0 | 216 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
| v_cvt_f32_f64 | e32 w64 | 20036 | 19819 | 0 | 1 | 0 | 216 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
| v_cvt_f32_f64 | e64 w64 | 20036 | 19819 | 0 | 1 | 0 | 216 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
### v_cvt_f32_f64 e32 w32 (v_cvt_f32_f64 v8, v[1:2]; s_endpgm)
- NanPayload: 1
- Unexplained: 216
  - Unexplained src [36a0000000000000]: want d 0x0 sd -, got d 0x1 sd -
  - Unexplained src [b6a0000000000000]: want d 0x80000000 sd -, got d 0x80000001 sd -
  - Unexplained src [379406a6fae1b9a7]: want d 0x0 sd -, got d 0xa035 sd -
  - Unexplained src [36a0000000000000]: want d 0x0 sd -, got d 0x1 sd -
  - Unexplained src [36a0000000000000]: want d 0x0 sd -, got d 0x1 sd -
  - Unexplained src [36a0000000000000]: want d 0x0 sd -, got d 0x1 sd -
  - NanPayload src [fff730e0790d2685]: want d 0xffb98703 sd -, got d 0xfff98703 sd -

