#include "common.hlsli"
float4 main(float4 p : SV_Position) : SV_Target0 {
    return push.color;
}
