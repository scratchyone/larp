#define RS "UAV(u0), RootConstants(num32BitConstants=4, b0)"
RWStructuredBuffer<float> outb : register(u0);
cbuffer K : register(b0) { float ka; float kb; float kc; uint iters; };
