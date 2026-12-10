#version 460
// Colour = root constants 0 and 1 (push bytes 0..8) as floats.
layout(push_constant, std430) uniform Push { uint w[62]; } p;
layout(location = 0) out vec4 o;
void main() { o = vec4(float(p.w[0]), float(p.w[1]), 0.0, 1.0); }
