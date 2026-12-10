#include "common.hlsli"
K(float x = asfloat((id * 2654435761u) & 0x42ffffffu) ; outb[id] = asuint(exp2(x));)
