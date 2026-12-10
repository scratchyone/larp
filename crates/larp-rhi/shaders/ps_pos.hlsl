#include "common.hlsli"
// The fragment's position as colour: equal across a coarse fragment under VRS.
float4 main(float4 p : SV_Position) : SV_Target0 {
    return float4(p.x / 64.0, p.y / 64.0, push.color.z, 1.0);
}
