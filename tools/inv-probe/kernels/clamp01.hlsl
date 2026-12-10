#include "common.hlsli"
K(float x = tz(id); outb[id] = asuint(min(max(x, 0.0f), 1.0f));)
