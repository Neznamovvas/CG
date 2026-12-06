#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    
    vec4 albedo;
    vec4 specularColor;
    float shininess;
    float padding1;
    vec2 padding2;
    
    vec4 lightDirection;
    vec4 lightColor;
    
    vec4 ambientColor;
} ubo;

layout(location = 0) out vec3 fragPos;
layout(location = 1) out vec3 fragNormal;

void main() {
    vec4 worldPos = ubo.model * vec4(inPosition, 1.0);
    gl_Position = ubo.proj * ubo.view * worldPos;
    fragPos = worldPos.xyz;
    
    // Используем матрицу нормалей для корректного вращения
    fragNormal = normalize(mat3(ubo.normalMatrix) * inNormal);
}