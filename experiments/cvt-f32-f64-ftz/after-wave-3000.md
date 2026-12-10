| op | form | cases | match | host-defined | NaN payload | approx | unexplained | needs f32 FTZ | dx.ops | note |
|---|---|---|---|---|---|---|---|---|---|---|
| v_cvt_f32_f64 | e32 w32 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e32 w32: 0.1s
| v_cvt_f32_f64 | e64 w32 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32: 0.0s
| v_cvt_f32_f64 | e32 w64 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e32 w64: 0.0s
| v_cvt_f32_f64 | e64 w64 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w64: 0.0s
| v_cvt_f32_f64 | e64 w32 abs=1 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 abs=1: 0.0s
| v_cvt_f32_f64 | e64 w32 neg=1 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 neg=1: 0.0s
| v_cvt_f32_f64 | e64 w32 neg=1 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 neg=1: 0.0s
| v_cvt_f32_f64 | e64 w32 abs=1 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 abs=1: 0.0s
| v_cvt_f32_f64 | e64 w32 omod=1 | 3036 | 2687 | 51 | 0 | 0 | 298 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 omod=1: 2.3s
| v_cvt_f32_f64 | e64 w32 omod=2 | 3036 | 2687 | 51 | 0 | 0 | 298 | 0 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 omod=2: 2.3s
| v_cvt_f32_f64 | e64 w32 omod=3 | 3036 | 2687 | 51 | 0 | 0 | 298 | 32 | [39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 omod=3: 2.4s
| v_cvt_f32_f64 | e64 w32 clamp | 3036 | 2738 | 298 | 0 | 0 | 0 | 0 | [7, 39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 clamp: 0.0s
| v_cvt_f32_f64 | e64 w32 omod=1 clamp | 3036 | 2738 | 298 | 0 | 0 | 0 | 0 | [7, 39, 40, 52, 59, 95, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 omod=1 clamp: 0.1s
| v_cvt_f32_f64 | e32 w32 exec=0x69965aa5 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 96, 111, 118, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e32 w32 exec=0x69965aa5: 0.1s
| v_cvt_f32_f64 | e64 w32 exec=0x69965aa5 | 3036 | 3036 | 0 | 0 | 0 | 0 | 0 | [39, 40, 52, 59, 96, 111, 118, 139, 140, 216, 217, 218] |  |
v_cvt_f32_f64 e64 w32 exec=0x69965aa5: 0.0s
| v_cvt_f32_f64 | e32 w64 exec=0xf0f00ff03c3ca55a | 0 | 0 | 0 | 0 | 0 | 0 | 0 | [] | translate: GFX10 code at 0x80: a lane mask holding lanes elsewhere read as data is not supported |
v_cvt_f32_f64 e32 w64 exec=0xf0f00ff03c3ca55a: 0.0s
| v_cvt_f32_f64 | e64 w64 exec=0xf0f00ff03c3ca55a | 0 | 0 | 0 | 0 | 0 | 0 | 0 | [] | translate: GFX10 code at 0x84: a lane mask holding lanes elsewhere read as data is not supported |
v_cvt_f32_f64 e64 w64 exec=0xf0f00ff03c3ca55a: 0.0s

### v_cvt_f32_f64 e64 w32 omod=1 (v_cvt_f32_f64 v8, v[1:2] mul:2; s_endpgm)
- Host("NaN propagated"): 51
- Unexplained: 298
  - Unexplained src [8000000000000000]: want d 0x0 sd -, got d 0x80000000 sd -
  - Unexplained src [8000000000000001]: want d 0x0 sd -, got d 0x80000000 sd -
  - Host("NaN propagated") src [7ff8000000000000]: want d 0x7fc00000 sd -, got d 0x7fffffff sd -
  - Host("NaN propagated") src [fff8000000000000]: want d 0xffc00000 sd -, got d 0x7fffffff sd -

### v_cvt_f32_f64 e64 w32 omod=2 (v_cvt_f32_f64 v8, v[1:2] mul:4; s_endpgm)
- Host("NaN propagated"): 51
- Unexplained: 298
  - Unexplained src [8000000000000000]: want d 0x0 sd -, got d 0x80000000 sd -
  - Unexplained src [8000000000000001]: want d 0x0 sd -, got d 0x80000000 sd -
  - Host("NaN propagated") src [7ff8000000000000]: want d 0x7fc00000 sd -, got d 0x7fffffff sd -
  - Host("NaN propagated") src [fff8000000000000]: want d 0xffc00000 sd -, got d 0x7fffffff sd -

### v_cvt_f32_f64 e64 w32 omod=3 (v_cvt_f32_f64 v8, v[1:2] div:2; s_endpgm)
- Host("NaN propagated"): 51
- Unexplained: 298
  - Unexplained src [8000000000000000]: want d 0x0 sd -, got d 0x80000000 sd -
  - Unexplained src [8000000000000001]: want d 0x0 sd -, got d 0x80000000 sd -
  - Host("NaN propagated") src [7ff8000000000000]: want d 0x7fc00000 sd -, got d 0x7fffffff sd -
  - Host("NaN propagated") src [fff8000000000000]: want d 0xffc00000 sd -, got d 0x7fffffff sd -

### v_cvt_f32_f64 e64 w32 clamp (v_cvt_f32_f64 v8, v[1:2] clamp; s_endpgm)
- Host("Saturate(-0) = +0"): 298
  - Host("Saturate(-0) = +0") src [8000000000000000]: want d 0x0 sd -, got d 0x80000000 sd -
  - Host("Saturate(-0) = +0") src [8000000000000001]: want d 0x0 sd -, got d 0x80000000 sd -

### v_cvt_f32_f64 e64 w32 omod=1 clamp (v_cvt_f32_f64 v8, v[1:2] mul:2 clamp; s_endpgm)
- Host("Saturate(-0) = +0"): 298
  - Host("Saturate(-0) = +0") src [8000000000000000]: want d 0x0 sd -, got d 0x80000000 sd -
  - Host("Saturate(-0) = +0") src [8000000000000001]: want d 0x0 sd -, got d 0x80000000 sd -

