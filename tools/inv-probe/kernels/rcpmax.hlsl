#include "common.hlsli"
K(float a = tz(id); float b = tz(id >> 3); outb[id] = asuint(1.0f / max(a, b));)
