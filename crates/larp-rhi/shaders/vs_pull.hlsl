#include "common.hlsli"
// Positions pulled from bufs[a.x] (float4 each); a.y is added to the vertex index.
float4 main(uint v : SV_VertexID) : SV_Position {
    return asfloat(bufs[push.a.x].Load4((v + push.a.y) * 16));
}
