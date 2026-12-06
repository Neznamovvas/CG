#version 450

layout(location = 0) in vec3 fragPos;
layout(location = 1) in vec3 fragNormal;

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

layout(location = 0) out vec4 outColor;

void main() {
    vec3 N = normalize(fragNormal);
    
    vec3 L = normalize(-ubo.lightDirection.xyz);
    
    
    vec3 V = normalize(vec3(0.0, 0.0, 3.0) - fragPos); 
    
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * ubo.lightColor.rgb * ubo.lightDirection.w;
    
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);
    vec3 specular = spec * ubo.specularColor.rgb * ubo.lightColor.rgb * ubo.lightDirection.w;
    
    vec3 ambient = ubo.ambientColor.rgb;
    
    vec3 result = (ambient + diffuse) * ubo.albedo.rgb + specular;
    
    outColor = vec4(result, 1.0);
}