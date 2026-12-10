#include "common.hlsli"
K(float x = spread(id); float y = spread2(id); outb[id] = asuint(x / y);)
