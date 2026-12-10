#include "common.hlsli"
K(float x = asfloat((id * 2654435761u) & 0x41ffffffu); outb[id] = asuint(sin(x));)
