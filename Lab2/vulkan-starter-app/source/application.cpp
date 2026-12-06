#include "application.hpp"

#include <imgui.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

namespace application {

namespace {

struct Mat4 { float m[16]; };

Mat4 identity() {
    Mat4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r;
}

Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            float s = 0;
            for (int k = 0; k < 4; ++k)
                s += a.m[k*4 + rr] * b.m[c*4 + k];
            r.m[c*4 + rr] = s;
        }
    return r;
}

Mat4 translate(float x, float y, float z) {
    Mat4 r = identity(); r.m[12] = x; r.m[13] = y; r.m[14] = z; return r;
}

Mat4 scale(float x, float y, float z) {
    Mat4 r = identity(); r.m[0] = x; r.m[5] = y; r.m[10] = z; return r;
}

Mat4 rotateX(float a) {
    Mat4 r = identity(); float c = cosf(a), s = sinf(a);
    r.m[5] = c; r.m[6] = s; r.m[9] = -s; r.m[10] = c; return r;
}

Mat4 rotateY(float a) {
    Mat4 r = identity(); float c = cosf(a), s = sinf(a);
    r.m[0] = c; r.m[2] = -s; r.m[8] = s; r.m[10] = c; return r;
}

Mat4 rotateZ(float a) {
    Mat4 r = identity(); float c = cosf(a), s = sinf(a);
    r.m[0] = c; r.m[1] = s; r.m[4] = -s; r.m[5] = c; return r;
}

Mat4 perspective(float fovy, float aspect, float zn, float zf) {
    float f = 1.0f / tanf(fovy * 0.5f);
    Mat4 r{};
    r.m[0]  = f / aspect;
    r.m[5]  = f;
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zn * zf) / (zn - zf);
    return r;
}

Mat4 lookAt(float ex,float ey,float ez,
            float cx,float cy,float cz,
            float ux,float uy,float uz) {
    float fx = cx-ex, fy = cy-ey, fz = cz-ez;
    float fl = sqrtf(fx*fx + fy*fy + fz*fz); fx/=fl; fy/=fl; fz/=fl;
    float sx = fy*uz - fz*uy, sy = fz*ux - fx*uz, sz = fx*uy - fy*ux;
    float sl = sqrtf(sx*sx + sy*sy + sz*sz); sx/=sl; sy/=sl; sz/=sl;
    float tx = sy*fz - sz*fy, ty = sz*fx - sx*fz, tz = sx*fy - sy*fx;
    Mat4 r = identity();
    r.m[0] = sx; r.m[4] = sy; r.m[8]  = sz;
    r.m[1] = tx; r.m[5] = ty; r.m[9]  = tz;
    r.m[2] = -fx; r.m[6] = -fy; r.m[10] = -fz;
    r.m[12] = -(sx*ex + sy*ey + sz*ez);
    r.m[13] = -(tx*ex + ty*ey + tz*ez);
    r.m[14] =  (fx*ex + fy*ey + fz*ez);
    return r;
}

// Для базовой лабы можно передавать нормали как есть, 
// но для корректного вращения фигуры мы будем использовать top-left 3x3 матрицы модели.
Mat4 normalMatrix(const Mat4& model) {
    Mat4 r = identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i*4 + j] = model.m[i*4 + j];
    return r;
}

struct Vertex { float pos[3]; float normal[3]; };

std::vector<Vertex> buildTruncatedTetrahedron(std::vector<uint32_t>& indices) {
    float s = 1.0f / sqrtf(3.0f);
    std::array<std::array<float,3>,4> tv = {{
        { s, s, s}, { s,-s,-s}, {-s, s,-s}, {-s,-s, s}
    }};

    int neighbors[4][3] = {
        {1,2,3},
        {0,3,2},
        {0,1,3},
        {0,2,1},
    };

    auto normalize = [](std::array<float,3>& v){
        float l = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        v[0]/=l; v[1]/=l; v[2]/=l;
    };

    int vidx[4][3];
    std::vector<Vertex> vertices;

    for (int c = 0; c < 4; ++c) {
        for (int n = 0; n < 3; ++n) {
            int j = neighbors[c][n];
            std::array<float,3> p = {
                tv[c][0] + (tv[j][0] - tv[c][0]) * (1.0f/3.0f),
                tv[c][1] + (tv[j][1] - tv[c][1]) * (1.0f/3.0f),
                tv[c][2] + (tv[j][2] - tv[c][2]) * (1.0f/3.0f),
            };
            normalize(p);
            vidx[c][n] = (int)vertices.size();
            vertices.push_back({{p[0], p[1], p[2]}, {0,0,0}});
        }
    }

    for (int c = 0; c < 4; ++c) {
        indices.push_back((uint32_t)vidx[c][0]);
        indices.push_back((uint32_t)vidx[c][1]);
        indices.push_back((uint32_t)vidx[c][2]);
    }

    int faces[4][3] = {
        {0, 1, 2},
        {0, 3, 1},
        {0, 2, 3},
        {1, 3, 2},
    };

    for (int f = 0; f < 4; ++f) {
        int a = faces[f][0], b = faces[f][1], c = faces[f][2];

        auto nb = [&](int corner, int other) -> int {
            for (int n = 0; n < 3; ++n)
                if (neighbors[corner][n] == other) return vidx[corner][n];
            return -1;
        };

        uint32_t hex[6] = {
            (uint32_t)nb(a,b), (uint32_t)nb(a,c), (uint32_t)nb(c,a),
            (uint32_t)nb(c,b), (uint32_t)nb(b,c), (uint32_t)nb(b,a),
        };

        for (int k = 1; k + 1 < 6; ++k) {
            indices.push_back(hex[0]);
            indices.push_back(hex[k]);
            indices.push_back(hex[k+1]);
        }
    }

    std::vector<std::array<float,3>> accumulated(vertices.size(), {0,0,0});
    
    for (size_t i = 0; i < indices.size(); i += 3) {
        uint32_t i0 = indices[i];
        uint32_t i1 = indices[i+1];
        uint32_t i2 = indices[i+2];
        
        auto& p0 = vertices[i0].pos;
        auto& p1 = vertices[i1].pos;
        auto& p2 = vertices[i2].pos;
        
        float e1[3] = { p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2] };
        float e2[3] = { p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2] };
        
        float n[3] = {
            e1[1]*e2[2] - e1[2]*e2[1],
            e1[2]*e2[0] - e1[0]*e2[2],
            e1[0]*e2[1] - e1[1]*e2[0]
        };
        
        for (int k = 0; k < 3; ++k) {
            accumulated[i0][k] += n[k];
            accumulated[i1][k] += n[k];
            accumulated[i2][k] += n[k];
        }
    }
    
    for (size_t i = 0; i < vertices.size(); ++i) {
        float len = sqrtf(accumulated[i][0]*accumulated[i][0] +
                          accumulated[i][1]*accumulated[i][1] +
                          accumulated[i][2]*accumulated[i][2]);
        if (len > 1e-6f) {
            // ИНВЕРТИРУЕМ нормали, чтобы они смотрели наружу
            vertices[i].normal[0] = -accumulated[i][0] / len;
            vertices[i].normal[1] = -accumulated[i][1] / len;
            vertices[i].normal[2] = -accumulated[i][2] / len;
        }
    }

    return vertices;
}

struct UniformData {
    Mat4 model;
    Mat4 view;
    Mat4 proj;
    Mat4 normalMatrix;
    
    float albedo[4];
    float specularColor[4];
    float shininess;
    float padding1;
    float padding2[2];
    
    float lightDirection[4];
    float lightColor[4];
    
    float ambientColor[4];
};

struct {
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

    VkBuffer uniform_buffer = VK_NULL_HANDLE;
    VmaAllocation uniform_allocation = VK_NULL_HANDLE;
    void* uniform_mapped = nullptr;

    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VmaAllocation index_allocation = VK_NULL_HANDLE;
    uint32_t index_count = 0;
} g;

// Параметры камеры (сферические координаты вокруг центра)
float g_cameraRadius = 3.0f;
float g_cameraYaw = 0.0f;
float g_cameraPitch = 0.0f;
float g_fov_deg = 45.0f;

// Параметры объекта
float g_pos[3]   = {0.0f, 0.0f, 0.0f};
float g_rot[3]   = {0.0f, 0.0f, 0.0f};
float g_scale[3] = {1.0f, 1.0f, 1.0f};

// Параметры материала
float g_albedo[3] = {0.8f, 0.3f, 0.3f};
float g_specularColor[3] = {1.0f, 1.0f, 1.0f};
float g_shininess = 32.0f;

// Параметры света
float g_lightDirection[3] = {0.0f, -1.0f, -1.0f};
float g_lightIntensity = 1.0f;
float g_lightColor[3] = {1.0f, 1.0f, 1.0f};

// Ambient
float g_ambientColor[3] = {0.1f, 0.1f, 0.1f};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buf, VmaAllocation& alloc, void** mapped = nullptr) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
               VMA_ALLOCATION_CREATE_MAPPED_BIT;
    ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VmaAllocationInfo out{};
    if (vmaCreateBuffer(ctx.allocator, &info, &ai, &buf, &alloc, &out) != VK_SUCCESS)
        return false;

    if (mapped) *mapped = out.pMappedData;
    return true;
}

std::vector<char> readFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return {}; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> data(sz);
    size_t got = fread(data.data(), 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) return {};
    return data;
}

VkShaderModule createShaderModuleFromBytes(VkDevice dev,
                                           const void* code, size_t size) {
    VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = reinterpret_cast<const uint32_t*>(code),
    };
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &info, nullptr, &m) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return m;
}

VkShaderModule createShaderModuleFromFile(VkDevice dev, const char* path) {
    std::vector<char> data = readFile(path);
    if (data.empty()) return VK_NULL_HANDLE;
    return createShaderModuleFromBytes(dev, data.data(), data.size());
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;
    VkDevice dev = ctx.device;

    std::vector<uint32_t> indices;
    std::vector<Vertex> vertices = buildTruncatedTetrahedron(indices);
    g.index_count = (uint32_t)indices.size();

    {
        VkDeviceSize sz = vertices.size() * sizeof(Vertex);
        if (!createBuffer(sz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          g.vertex_buffer, g.vertex_allocation)) {
            shutdown();
            return false;
        }
        void* data = nullptr;
        vmaMapMemory(ctx.allocator, g.vertex_allocation, &data);
        memcpy(data, vertices.data(), (size_t)sz);
        vmaUnmapMemory(ctx.allocator, g.vertex_allocation);
    }

    {
        VkDeviceSize sz = indices.size() * sizeof(uint32_t);
        if (!createBuffer(sz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                          g.index_buffer, g.index_allocation)) {
            shutdown();
            return false;
        }
        void* data = nullptr;
        vmaMapMemory(ctx.allocator, g.index_allocation, &data);
        memcpy(data, indices.data(), (size_t)sz);
        vmaUnmapMemory(ctx.allocator, g.index_allocation);
    }

    {
        VkDeviceSize sz = sizeof(UniformData);
        if (!createBuffer(sz, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          g.uniform_buffer, g.uniform_allocation,
                          &g.uniform_mapped)) {
            shutdown();
            return false;
        }
    }

    {
        VkDescriptorSetLayoutBinding binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        VkDescriptorSetLayoutCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &binding,
        };
        if (vkCreateDescriptorSetLayout(dev, &info, nullptr,
                                        &g.descriptor_set_layout) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }

    {
        VkDescriptorPoolSize pool_size = {
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
        };
        VkDescriptorPoolCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        };
        if (vkCreateDescriptorPool(dev, &info, nullptr, &g.descriptor_pool) != VK_SUCCESS) {
            shutdown();
            return false;
        }

        VkDescriptorSetAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = g.descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &g.descriptor_set_layout,
        };
        if (vkAllocateDescriptorSets(dev, &ai, &g.descriptor_set) != VK_SUCCESS) {
            shutdown();
            return false;
        }

        VkDescriptorBufferInfo buf_info = {
            .buffer = g.uniform_buffer,
            .offset = 0,
            .range  = sizeof(UniformData),
        };
        VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = g.descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &buf_info,
        };
        vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    }

    VkShaderModule vert = createShaderModuleFromFile(dev, "D:/learning/CG/Lab2/vulkan-starter-app/shaders/shader.vert.spv");
    VkShaderModule frag = createShaderModuleFromFile(dev, "D:/learning/CG/Lab2/vulkan-starter-app/shaders/shader.frag.spv");

    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
        if (vert) vkDestroyShaderModule(dev, vert, nullptr);
        if (frag) vkDestroyShaderModule(dev, frag, nullptr);
        shutdown();
        return false;
    }

    VkPushConstantRange push_range = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = 16,
    };
    
    {
        VkPipelineLayoutCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &g.descriptor_set_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        };
        if (vkCreatePipelineLayout(dev, &info, nullptr, &g.pipeline_layout) != VK_SUCCESS) {
            vkDestroyShaderModule(dev, vert, nullptr);
            vkDestroyShaderModule(dev, frag, nullptr);
            shutdown();
            return false;
        }
    }
    
    {
        VkPipelineShaderStageCreateInfo stages[] = {
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vert,
                .pName = "main",
            },
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = frag,
                .pName = "main",
            },
        };

        VkVertexInputBindingDescription bind = {
            .binding = 0,
            .stride = sizeof(Vertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        };
        
        VkVertexInputAttributeDescription attrs[2] = {
            {
                .location = 0,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = offsetof(Vertex, pos),
            },
            {
                .location = 1,
                .binding = 0,
                .format = VK_FORMAT_R32G32B32_SFLOAT,
                .offset = offsetof(Vertex, normal),
            },
        };

        VkPipelineVertexInputStateCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &bind,
            .vertexAttributeDescriptionCount = 2,
            .pVertexAttributeDescriptions = attrs,
        };

        VkPipelineInputAssemblyStateCreateInfo ia = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .primitiveRestartEnable = VK_FALSE,
        };

        VkPipelineViewportStateCreateInfo vp = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };

        VkPipelineRasterizationStateCreateInfo rs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .depthClampEnable = VK_FALSE,
            .rasterizerDiscardEnable = VK_FALSE,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_FALSE,
            .lineWidth = 1.0f,
        };

        VkPipelineMultisampleStateCreateInfo ms = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };

        VkPipelineDepthStencilStateCreateInfo ds = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
            .depthBoundsTestEnable = VK_FALSE,
            .stencilTestEnable = VK_FALSE,
        };

        VkPipelineColorBlendAttachmentState cba = {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        VkPipelineColorBlendStateCreateInfo cb = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cba,
        };

        VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dyn_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dyn,
        };

        VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vp,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pDepthStencilState = &ds,
            .pColorBlendState = &cb,
            .pDynamicState = &dyn_state,
            .layout = g.pipeline_layout,
            .renderPass = ctx.render_pass,
            .subpass = 0,
        };

        if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr,
                                      &g.pipeline) != VK_SUCCESS) {
            vkDestroyShaderModule(dev, vert, nullptr);
            vkDestroyShaderModule(dev, frag, nullptr);
            shutdown();
            return false;
        }
    }

    vkDestroyShaderModule(dev, vert, nullptr);
    vkDestroyShaderModule(dev, frag, nullptr);

    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    if (ctx.device) vkDeviceWaitIdle(ctx.device);

    if (g.pipeline)             { vkDestroyPipeline(ctx.device, g.pipeline, nullptr); g.pipeline = VK_NULL_HANDLE; }
    if (g.pipeline_layout)      { vkDestroyPipelineLayout(ctx.device, g.pipeline_layout, nullptr); g.pipeline_layout = VK_NULL_HANDLE; }
    if (g.descriptor_pool)      { vkDestroyDescriptorPool(ctx.device, g.descriptor_pool, nullptr); g.descriptor_pool = VK_NULL_HANDLE; }
    if (g.descriptor_set_layout){ vkDestroyDescriptorSetLayout(ctx.device, g.descriptor_set_layout, nullptr); g.descriptor_set_layout = VK_NULL_HANDLE; }

    if (g.uniform_buffer) { vmaDestroyBuffer(ctx.allocator, g.uniform_buffer, g.uniform_allocation); g.uniform_buffer = VK_NULL_HANDLE; g.uniform_allocation = VK_NULL_HANDLE; }
    if (g.vertex_buffer)  { vmaDestroyBuffer(ctx.allocator, g.vertex_buffer,  g.vertex_allocation);  g.vertex_buffer = VK_NULL_HANDLE;  g.vertex_allocation = VK_NULL_HANDLE; }
    if (g.index_buffer)   { vmaDestroyBuffer(ctx.allocator, g.index_buffer,   g.index_allocation);   g.index_buffer = VK_NULL_HANDLE;   g.index_allocation = VK_NULL_HANDLE; }
}

void update(double time) {
    (void)time;

    ImGui::Begin("Controls");

    ImGui::Text("Camera");
    ImGui::SliderFloat("Radius", &g_cameraRadius, 1.0f, 10.0f);
    ImGui::SliderFloat("Yaw", &g_cameraYaw, -3.14159f, 3.14159f);
    ImGui::SliderFloat("Pitch", &g_cameraPitch, -1.5f, 1.5f);
    ImGui::SliderFloat("FOV (deg)", &g_fov_deg, 10.0f, 120.0f);

    ImGui::Separator();
    ImGui::Text("Object");
    ImGui::SliderFloat3("Pos", g_pos, -3.0f, 3.0f);
    ImGui::SliderFloat3("Rot", g_rot, -3.14159f, 3.14159f);
    ImGui::SliderFloat3("Scale", g_scale, 0.1f, 3.0f);

    ImGui::Separator();
    ImGui::Text("Material");
    ImGui::ColorEdit3("Albedo", g_albedo);
    ImGui::ColorEdit3("Specular", g_specularColor);
    ImGui::SliderFloat("Shininess", &g_shininess, 1.0f, 256.0f);

    ImGui::Separator();
    ImGui::Text("Light");
    ImGui::SliderFloat3("Direction", g_lightDirection, -1.0f, 1.0f);
    ImGui::SliderFloat("Intensity", &g_lightIntensity, 0.0f, 5.0f);
    ImGui::ColorEdit3("Light Color", g_lightColor);

    ImGui::Separator();
    ImGui::Text("Ambient");
    ImGui::ColorEdit3("Ambient Color", g_ambientColor);

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;

    Mat4 S = scale(g_scale[0], g_scale[1], g_scale[2]);
    Mat4 R = mul(rotateZ(g_rot[2]), mul(rotateY(g_rot[1]), rotateX(g_rot[0])));
    Mat4 T = translate(g_pos[0], g_pos[1], g_pos[2]);
    Mat4 model = mul(T, mul(R, S));
    
    Mat4 nm = normalMatrix(model);

    float aspect = (float)ctx.swapchain_extent.width /
                   (float)ctx.swapchain_extent.height;

    // Сферические координаты камеры (всегда смотрит в центр)
    float camX = g_cameraRadius * cosf(g_cameraPitch) * sinf(g_cameraYaw);
    float camY = g_cameraRadius * sinf(g_cameraPitch);
    float camZ = g_cameraRadius * cosf(g_cameraPitch) * cosf(g_cameraYaw);
    
    Mat4 view = lookAt(camX, camY, camZ,
                       0.0f, 0.0f, 0.0f,
                       0.0f, 1.0f, 0.0f);
    Mat4 proj = perspective(g_fov_deg * 3.14159265f / 180.0f,
                            aspect, 0.1f, 100.0f);

    UniformData u{};
    u.model = model;
    u.view  = view;
    u.proj  = proj;
    u.normalMatrix = nm;
    
    u.albedo[0] = g_albedo[0]; u.albedo[1] = g_albedo[1]; u.albedo[2] = g_albedo[2]; u.albedo[3] = 1.0f;
    u.specularColor[0] = g_specularColor[0]; u.specularColor[1] = g_specularColor[1]; u.specularColor[2] = g_specularColor[2]; u.specularColor[3] = 1.0f;
    u.shininess = g_shininess;
    u.padding1 = 0.0f;
    u.padding2[0] = 0.0f; u.padding2[1] = 0.0f;
    
    float ld[3] = { g_lightDirection[0], g_lightDirection[1], g_lightDirection[2] };
    float len = sqrtf(ld[0]*ld[0] + ld[1]*ld[1] + ld[2]*ld[2]);
    if (len > 1e-6f) { ld[0]/=len; ld[1]/=len; ld[2]/=len; }
    u.lightDirection[0] = ld[0]; u.lightDirection[1] = ld[1]; u.lightDirection[2] = ld[2]; u.lightDirection[3] = g_lightIntensity;
    u.lightColor[0] = g_lightColor[0]; u.lightColor[1] = g_lightColor[1]; u.lightColor[2] = g_lightColor[2]; u.lightColor[3] = 1.0f;
    
    u.ambientColor[0] = g_ambientColor[0]; u.ambientColor[1] = g_ambientColor[1]; u.ambientColor[2] = g_ambientColor[2]; u.ambientColor[3] = 1.0f;

    memcpy(g.uniform_mapped, &u, sizeof(u));

    VkCommandBuffer cb = fd.command_buffer;

    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &begin);

    VkClearValue clears[2] = {};
    clears[0].color = {{ 0.05f, 0.05f, 0.08f, 1.0f }};
    clears[1].depthStencil = { 1.0f, 0 };

    VkRenderPassBeginInfo rp = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = ctx.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = { .extent = ctx.swapchain_extent },
        .clearValueCount = 2,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cb, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport = {
        .x = 0.0f, .y = 0.0f,
        .width  = (float)ctx.swapchain_extent.width,
        .height = (float)ctx.swapchain_extent.height,
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    VkRect2D scissor = { .offset = {0, 0}, .extent = ctx.swapchain_extent };
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &scissor);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.pipeline);

    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &g.vertex_buffer, &offset);
    vkCmdBindIndexBuffer(cb, g.index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            g.pipeline_layout, 0, 1, &g.descriptor_set, 0, nullptr);

    vkCmdDrawIndexed(cb, g.index_count, 1, 0, 0, 0);

    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

}