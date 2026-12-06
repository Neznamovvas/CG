#version 450

layout(location = 0) in vec2 fragTexCoord;

layout(set = 0, binding = 1) uniform sampler2D texSampler;

layout(push_constant) uniform PushConstants {
    float time;
    int enableWeird;
    float modColor;
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    vec2 uv = fragTexCoord;

    vec3 colorMod = vec3(1.0 + pc.modColor * sin(pc.time * 2.0),
                         1.0,
                         1.0 + pc.modColor * cos(pc.time * 2.0));

    if (pc.enableWeird == 0) {
        vec4 col = texture(texSampler, uv);
        outColor = vec4(col.rgb * colorMod, col.a);
    } else {
        vec2 uv1 = uv + vec2(sin(pc.time * 1.5 + uv.y * 8.0) * 0.05,
                             cos(pc.time * 1.2 + uv.x * 8.0) * 0.05);

        vec2 uv2 = uv1 + vec2(0.01, 0.01);
        vec2 uv3 = uv1 - vec2(0.01, 0.01);
        vec2 uv4 = uv1 + vec2(0.02, -0.01);

        vec4 c1 = texture(texSampler, uv1);
        vec4 c2 = texture(texSampler, uv2);
        vec4 c3 = texture(texSampler, uv3);
        vec4 c4 = texture(texSampler, uv4);

        vec4 mixed = (c1 + c2 + c3 + c4) * 0.25;

        outColor = vec4(mixed.rgb * colorMod, mixed.a);
    }
}