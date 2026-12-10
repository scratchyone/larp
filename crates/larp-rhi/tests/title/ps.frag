#version 450
layout(location=0) in vec4 c;
layout(location=0) out vec4 o;
layout(push_constant) uniform P { vec4 k; } pc;
void main(){ o = c * pc.k; }
