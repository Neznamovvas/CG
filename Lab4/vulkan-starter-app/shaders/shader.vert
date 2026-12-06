#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    mat4 model;
} ubo;

layout(set = 0, binding = 1) uniform ShadowData {
    mat4 lightSpaceMatrix;
    mat4 shadowModel; // Не используется, но нужен для выравнивания
} shadow;

layout(location = 0) out vec2 fragTexCoord;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragPos;
layout(location = 3) out vec4 fragLightSpacePos;

void main() {
    vec4 worldPos = ubo.model * vec4(inPosition, 1.0);
    gl_Position = ubo.proj * ubo.view * worldPos;
    
    fragTexCoord = inTexCoord;
    fragPos = worldPos.xyz;
    fragNormal = normalize(mat3(ubo.model) * inNormal);
    fragLightSpacePos = shadow.lightSpaceMatrix * worldPos;
}