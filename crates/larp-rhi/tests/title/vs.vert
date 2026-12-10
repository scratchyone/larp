#version 450
layout(location=0) in vec4 p;
layout(location=0) out vec4 c;
layout(push_constant) uniform P { vec4 k; } pc;
void main(){ gl_Position = p * pc.k.x; c = p.yzwx; }
