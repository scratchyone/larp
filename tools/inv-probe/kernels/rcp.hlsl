#include "common.hlsli"
K(float x = spread(id); outb[id] = asuint(1.0f / x);)
