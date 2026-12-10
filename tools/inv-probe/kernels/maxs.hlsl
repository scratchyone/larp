#include "common.hlsli"
K(float a = tz(id); float b = tz(id >> 3); outb[id] = asuint(max(a * ka, b * ka));)
