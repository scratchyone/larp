#include "common.hlsli"
K(float x = spread(id); outb[id] = asuint(log2(x));)
