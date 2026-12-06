#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragPos;
layout(location = 3) in vec4 fragLightSpacePos;

layout(set = 0, binding = 2) uniform sampler2D texSampler;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform PushConstants {
    float time;
    int enableWeird;
    float modColor;
    float depthBias;
    vec4 cameraPos; 
} pc;

layout(location = 0) out vec4 outColor;

float calculateShadow(vec4 fragPosLightSpace) {
    vec3 projCoords = fragPosLightSpace.xyz / fragPosLightSpace.w;
    projCoords = projCoords * 0.5 + 0.5;
    
    if (projCoords.z > 1.0) return 1.0;
    
    return texture(shadowMap, vec3(projCoords.xy, projCoords.z));
}

void main() {
    vec2 uv = fragTexCoord;
    
    vec4 albedo = texture(texSampler, uv);
    if (pc.enableWeird == 1) {
        vec2 uv1 = uv + vec2(sin(pc.time * 1.5 + uv.y * 8.0) * 0.05, cos(pc.time * 1.2 + uv.x * 8.0) * 0.05);
        vec4 c1 = texture(texSampler, uv1);
        vec4 c2 = texture(texSampler, uv1 + vec2(0.01, 0.01));
        vec4 c3 = texture(texSampler, uv1 - vec2(0.01, 0.01));
        albedo = (c1 + c2 + c3) / 3.0;
    }

    vec3 N = normalize(fragNormal);
    vec3 L = normalize(vec3(-0.4, -1.0, -0.4)); // Совпадает с g_lightDir по умолчанию
    vec3 V = normalize(pc.cameraPos.xyz - fragPos);
    vec3 H = normalize(L + V);
    
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * vec3(1.0) * 0.8;
    
    float spec = pow(max(dot(N, H), 0.0), 32.0);
    vec3 specular = spec * vec3(1.0) * 0.5;

    vec3 ambient = vec3(0.2);
    vec3 color = (ambient + diffuse) * albedo.rgb + specular;

    float shadow = calculateShadow(fragLightSpacePos);
    float shadowFactor = mix(0.4, 1.0, shadow); // В тени цвет умножается на 0.4
    color = color * shadowFactor;

    outColor = vec4(color, albedo.a);
}