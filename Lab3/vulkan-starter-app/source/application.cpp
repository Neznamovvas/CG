#include "application.hpp"

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>
#include <string>

namespace application {

namespace {

struct Mat4 { float m[16]; };

Mat4 identity() { Mat4 r{}; r.m[0]=r.m[5]=r.m[10]=r.m[15]=1.0f; return r; }
Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r{}; for(int c=0;c<4;++c) for(int rr=0;rr<4;++rr) { float s=0; for(int k=0;k<4;++k) s+=a.m[k*4+rr]*b.m[c*4+k]; r.m[c*4+rr]=s; } return r;
}
Mat4 translate(float x,float y,float z) { Mat4 r=identity(); r.m[12]=x; r.m[13]=y; r.m[14]=z; return r; }
Mat4 scale(float x,float y,float z) { Mat4 r=identity(); r.m[0]=x; r.m[5]=y; r.m[10]=z; return r; }
Mat4 rotateX(float a) { Mat4 r=identity(); float c=cosf(a),s=sinf(a); r.m[5]=c; r.m[6]=s; r.m[9]=-s; r.m[10]=c; return r; }
Mat4 rotateY(float a) { Mat4 r=identity(); float c=cosf(a),s=sinf(a); r.m[0]=c; r.m[2]=-s; r.m[8]=s; r.m[10]=c; return r; }
Mat4 rotateZ(float a) { Mat4 r=identity(); float c=cosf(a),s=sinf(a); r.m[0]=c; r.m[1]=s; r.m[4]=-s; r.m[5]=c; return r; }
Mat4 perspective(float fovy,float aspect,float zn,float zf) {
    float f=1.0f/tanf(fovy*0.5f); Mat4 r{}; r.m[0]=f/aspect; r.m[5]=f; r.m[10]=zf/(zn-zf); r.m[11]=-1.0f; r.m[14]=(zn*zf)/(zn-zf); return r;
}
Mat4 ortho(float l,float r_,float b,float t,float zn,float zf) {
    Mat4 r=identity(); r.m[0]=2.0f/(r_-l); r.m[5]=2.0f/(t-b); r.m[10]=1.0f/(zn-zf); r.m[12]=-(r_+l)/(r_-l); r.m[13]=-(t+b)/(t-b); r.m[14]=zn/(zn-zf); return r;
}
Mat4 lookAt(float ex,float ey,float ez,float cx,float cy,float cz,float ux,float uy,float uz) {
    float fx=cx-ex,fy=cy-ey,fz=cz-ez,fl=sqrtf(fx*fx+fy*fy+fz*fz); fx/=fl; fy/=fl; fz/=fl;
    float sx=fy*uz-fz*uy,sy=fz*ux-fx*uz,sz=fx*uy-fy*ux,sl=sqrtf(sx*sx+sy*sy+sz*sz); sx/=sl; sy/=sl; sz/=sl;
    float tx=sy*fz-sz*fy,ty=sz*fx-sx*fz,tz=sx*fy-sy*fx;
    Mat4 r=identity(); r.m[0]=sx; r.m[4]=sy; r.m[8]=sz; r.m[1]=tx; r.m[5]=ty; r.m[9]=tz; r.m[2]=-fx; r.m[6]=-fy; r.m[10]=-fz;
    r.m[12]=-(sx*ex+sy*ey+sz*ez); r.m[13]=-(tx*ex+ty*ey+tz*ez); r.m[14]=(fx*ex+fy*ey+fz*ez); return r;
}


struct Vertex { float pos[3]; float uv[2]; };

std::vector<Vertex> buildTruncatedTetrahedron(std::vector<uint32_t>& indices) {
    float s = 1.0f / sqrtf(3.0f);
    std::array<std::array<float,3>,4> tv = {{
        { s, s, s}, { s,-s,-s}, {-s, s,-s}, {-s,-s, s}
    }};
    int neighbors[4][3] = {{1,2,3},{0,3,2},{0,1,3},{0,2,1}};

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
            float u = atan2f(p[2], p[0]) / (2.0f * 3.14159265f) + 0.5f;
            float v = asinf(p[1]) / 3.14159265f + 0.5f;
            vertices.push_back({{p[0], p[1], p[2]}, {u, v}});
        }
    }

    for (int c = 0; c < 4; ++c) {
        indices.push_back((uint32_t)vidx[c][0]);
        indices.push_back((uint32_t)vidx[c][1]);
        indices.push_back((uint32_t)vidx[c][2]);
    }

    int faces[4][3] = {{0,1,2},{0,3,1},{0,2,3},{1,3,2}};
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
    return vertices;
}

struct UniformData { Mat4 view; Mat4 proj; Mat4 model; };

struct PushConstants {
    float time;
    int enableWeird;
    float modColor;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    std::string path;
};

struct {
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> descriptor_sets;

    VkBuffer uniform_buffer = VK_NULL_HANDLE;
    VmaAllocation uniform_allocation = VK_NULL_HANDLE;
    void* uniform_mapped = nullptr;

    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VmaAllocation index_allocation = VK_NULL_HANDLE;
    uint32_t index_count = 0;

    std::vector<Texture> textures;
    VkSampler sampler = VK_NULL_HANDLE;
    int currentMaterial = 0;
} g;

float g_pos[3]   = {0.0f, 0.0f, 0.0f};
float g_rot[3]   = {0.0f, 0.0f, 0.0f};
float g_scale[3] = {1.0f, 1.0f, 1.0f};
int   g_projection = 0;
float g_fov_deg = 45.0f;

bool g_weirdSampling = false;
float g_modColor = 0.3f;


bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buf, VmaAllocation& alloc, void** mapped = nullptr) {
    auto& ctx = graphics::internal::context;
    VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VmaAllocationInfo out{};
    if (vmaCreateBuffer(ctx.allocator, &info, &ai, &buf, &alloc, &out) != VK_SUCCESS) return false;
    if (mapped) *mapped = out.pMappedData;
    return true;
}

bool createDeviceLocalBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buf, VmaAllocation& alloc) {
    auto& ctx = graphics::internal::context;
    VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    return vmaCreateBuffer(ctx.allocator, &info, &ai, &buf, &alloc, nullptr) == VK_SUCCESS;
}

void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
    auto& ctx = graphics::internal::context;
    VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = ctx.graphics_queue_index };
    VkCommandPool pool;
    vkCreateCommandPool(ctx.device, &pool_info, nullptr, &pool);
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(ctx.device, &ai, &cb);
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cb, &begin);
    VkBufferCopy copy = { 0, 0, size };
    vkCmdCopyBuffer(cb, src, dst, 1, &copy);
    vkEndCommandBuffer(cb);
    VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);
    vkFreeCommandBuffers(ctx.device, pool, 1, &cb);
    vkDestroyCommandPool(ctx.device, pool, nullptr);
}

void copyBufferToImage(VkBuffer buffer, VkImage image, uint32_t width, uint32_t height) {
    auto& ctx = graphics::internal::context;
    VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = ctx.graphics_queue_index };
    VkCommandPool pool;
    vkCreateCommandPool(ctx.device, &pool_info, nullptr, &pool);
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    vkAllocateCommandBuffers(ctx.device, &ai, &cb);
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cb, &begin);

    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkBufferImageCopy region = { 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, { width, height, 1 } };
    vkCmdCopyBufferToImage(cb, buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier barrier2 = barrier;
    barrier2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier2);

    vkEndCommandBuffer(cb);
    VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);
    vkFreeCommandBuffers(ctx.device, pool, 1, &cb);
    vkDestroyCommandPool(ctx.device, pool, nullptr);
}

bool loadTexture(const std::string& path, Texture& tex) {
    auto& ctx = graphics::internal::context;
    int w, h, c;
    stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &c, STBI_rgb_alpha);
    if (!pixels) { std::cerr << "Failed to load " << path << "\n"; return false; }
    VkDeviceSize sz = (VkDeviceSize)w * h * 4;

    VkBuffer staging; VmaAllocation staging_alloc;
    if (!createBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_alloc)) { stbi_image_free(pixels); return false; }
    void* data; vmaMapMemory(ctx.allocator, staging_alloc, &data);
    memcpy(data, pixels, (size_t)sz);
    vmaUnmapMemory(ctx.allocator, staging_alloc);
    stbi_image_free(pixels);

    VkImageCreateInfo img_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_SRGB, .extent = {(uint32_t)w, (uint32_t)h, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo img_alloc = {};
    img_alloc.usage = VMA_MEMORY_USAGE_AUTO;
    img_alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateImage(ctx.allocator, &img_info, &img_alloc, &tex.image, &tex.allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(ctx.allocator, staging, staging_alloc); return false;
    }
    copyBufferToImage(staging, tex.image, w, h);
    vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);

    VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = tex.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_SRGB,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCreateImageView(ctx.device, &view_info, nullptr, &tex.view);
    tex.path = path;
    return true;
}

std::vector<char> readFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { std::cerr << "Failed to open " << path << "\n"; return {}; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> data(sz); fread(data.data(), 1, sz, f); fclose(f);
    return data;
}

VkShaderModule createShaderModuleFromFile(VkDevice dev, const char* path) {
    auto data = readFile(path);
    if (data.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo info = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = data.size(), .pCode = reinterpret_cast<const uint32_t*>(data.data()) };
    VkShaderModule m;
    vkCreateShaderModule(dev, &info, nullptr, &m);
    return m;
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;
    VkDevice dev = ctx.device;

    std::vector<uint32_t> indices;
    std::vector<Vertex> vertices = buildTruncatedTetrahedron(indices);
    g.index_count = (uint32_t)indices.size();

    
    {
        VkBuffer staging; VmaAllocation staging_alloc;
        VkDeviceSize sz = vertices.size() * sizeof(Vertex);
        if (!createBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_alloc)) { shutdown(); return false; }
        void* data; vmaMapMemory(ctx.allocator, staging_alloc, &data);
        memcpy(data, vertices.data(), (size_t)sz);
        vmaUnmapMemory(ctx.allocator, staging_alloc);
        if (!createDeviceLocalBuffer(sz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, g.vertex_buffer, g.vertex_allocation)) { shutdown(); return false; }
        copyBuffer(staging, g.vertex_buffer, sz);
        vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
    }

    
    {
        VkBuffer staging; VmaAllocation staging_alloc;
        VkDeviceSize sz = indices.size() * sizeof(uint32_t);
        if (!createBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging, staging_alloc)) { shutdown(); return false; }
        void* data; vmaMapMemory(ctx.allocator, staging_alloc, &data);
        memcpy(data, indices.data(), (size_t)sz);
        vmaUnmapMemory(ctx.allocator, staging_alloc);
        if (!createDeviceLocalBuffer(sz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, g.index_buffer, g.index_allocation)) { shutdown(); return false; }
        copyBuffer(staging, g.index_buffer, sz);
        vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
    }

    
    {
        VkDeviceSize sz = sizeof(UniformData);
        if (!createBuffer(sz, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, g.uniform_buffer, g.uniform_allocation, &g.uniform_mapped)) { shutdown(); return false; }
    }

    
    g.textures.resize(3);
    if (!loadTexture("D:/learning/CG/Lab3/vulkan-starter-app/textures/albedo.png", g.textures[0])) { shutdown(); return false; }
    if (!loadTexture("D:/learning/CG/Lab3/vulkan-starter-app/textures/albedo2.jpg", g.textures[1])) { shutdown(); return false; }
    if (!loadTexture("D:/learning/CG/Lab3/vulkan-starter-app/textures/albedo3.jpg", g.textures[2])) { shutdown(); return false; }

    
    VkSamplerCreateInfo samp_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_FALSE, .maxAnisotropy = 1.0f,
        .compareEnable = VK_FALSE, .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    };
    vkCreateSampler(dev, &samp_info, nullptr, &g.sampler);

    
    {
        VkDescriptorSetLayoutBinding bindings[2] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        VkDescriptorSetLayoutCreateInfo info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(dev, &info, nullptr, &g.descriptor_set_layout) != VK_SUCCESS) { shutdown(); return false; }
    }

    
    {
        VkDescriptorPoolSize pool_sizes[2] = {
            { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 3 },
            { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 3 },
        };
        VkDescriptorPoolCreateInfo info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 3, .poolSizeCount = 2, .pPoolSizes = pool_sizes };
        if (vkCreateDescriptorPool(dev, &info, nullptr, &g.descriptor_pool) != VK_SUCCESS) { shutdown(); return false; }
    }

    
    g.descriptor_sets.resize(3);
    for (int i = 0; i < 3; ++i) {
        VkDescriptorSetAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g.descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &g.descriptor_set_layout };
        if (vkAllocateDescriptorSets(dev, &ai, &g.descriptor_sets[i]) != VK_SUCCESS) { shutdown(); return false; }

        VkDescriptorBufferInfo buf_info = { .buffer = g.uniform_buffer, .offset = 0, .range = sizeof(UniformData) };
        VkDescriptorImageInfo img_info = { .sampler = g.sampler, .imageView = g.textures[i].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        VkWriteDescriptorSet writes[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &buf_info },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &img_info },
        };
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);
    }

    
    VkShaderModule vert = createShaderModuleFromFile(dev, "D:/learning/CG/Lab3/vulkan-starter-app/shaders/shader.vert.spv");
    VkShaderModule frag = createShaderModuleFromFile(dev, "D:/learning/CG/Lab3/vulkan-starter-app/shaders/shader.frag.spv");
    if (!vert || !frag) { if(vert)vkDestroyShaderModule(dev,vert,nullptr); if(frag)vkDestroyShaderModule(dev,frag,nullptr); shutdown(); return false; }

    
    VkPushConstantRange push_range = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };

    
    {
        VkPipelineLayoutCreateInfo info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g.descriptor_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range };
        if (vkCreatePipelineLayout(dev, &info, nullptr, &g.pipeline_layout) != VK_SUCCESS) { vkDestroyShaderModule(dev,vert,nullptr); vkDestroyShaderModule(dev,frag,nullptr); shutdown(); return false; }
    }

    
    {
        VkPipelineShaderStageCreateInfo stages[] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
        };
        VkVertexInputBindingDescription bind = { .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputAttributeDescription attrs[2] = {
            { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, pos) },
            { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, uv) },
        };
        VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &bind, .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attrs };
        VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
        VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
        VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
        VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
        VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL };
        VkPipelineColorBlendAttachmentState cba = { .blendEnable = VK_FALSE, .colorWriteMask = 0xF };
        VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };
        VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dyn_state = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn };

        VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages,
            .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
            .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dyn_state,
            .layout = g.pipeline_layout, .renderPass = ctx.render_pass, .subpass = 0,
        };
        if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &g.pipeline) != VK_SUCCESS) { vkDestroyShaderModule(dev,vert,nullptr); vkDestroyShaderModule(dev,frag,nullptr); shutdown(); return false; }
    }

    vkDestroyShaderModule(dev, vert, nullptr);
    vkDestroyShaderModule(dev, frag, nullptr);
    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    if (ctx.device) vkDeviceWaitIdle(ctx.device);

    if (g.pipeline) { vkDestroyPipeline(ctx.device, g.pipeline, nullptr); g.pipeline = VK_NULL_HANDLE; }
    if (g.pipeline_layout) { vkDestroyPipelineLayout(ctx.device, g.pipeline_layout, nullptr); g.pipeline_layout = VK_NULL_HANDLE; }
    if (g.descriptor_pool) { vkDestroyDescriptorPool(ctx.device, g.descriptor_pool, nullptr); g.descriptor_pool = VK_NULL_HANDLE; }
    if (g.descriptor_set_layout) { vkDestroyDescriptorSetLayout(ctx.device, g.descriptor_set_layout, nullptr); g.descriptor_set_layout = VK_NULL_HANDLE; }
    if (g.sampler) { vkDestroySampler(ctx.device, g.sampler, nullptr); g.sampler = VK_NULL_HANDLE; }

    for (auto& tex : g.textures) {
        if (tex.view) vkDestroyImageView(ctx.device, tex.view, nullptr);
        if (tex.image) vmaDestroyImage(ctx.allocator, tex.image, tex.allocation);
    }
    g.textures.clear();

    if (g.uniform_buffer) { vmaDestroyBuffer(ctx.allocator, g.uniform_buffer, g.uniform_allocation); g.uniform_buffer = VK_NULL_HANDLE; }
    if (g.vertex_buffer) { vmaDestroyBuffer(ctx.allocator, g.vertex_buffer, g.vertex_allocation); g.vertex_buffer = VK_NULL_HANDLE; }
    if (g.index_buffer) { vmaDestroyBuffer(ctx.allocator, g.index_buffer, g.index_allocation); g.index_buffer = VK_NULL_HANDLE; }
}

void update(double time) {
    (void)time;
    ImGui::Begin("Controls");

    ImGui::Text("Projection");
    ImGui::RadioButton("Perspective", &g_projection, 0); ImGui::SameLine();
    ImGui::RadioButton("Orthographic", &g_projection, 1);
    if (g_projection == 0) ImGui::SliderFloat("FOV", &g_fov_deg, 10.0f, 120.0f);

    ImGui::SliderFloat3("Position", g_pos, -3.0f, 3.0f);
    ImGui::SliderFloat3("Rotation", g_rot, -3.14159f, 3.14159f);
    ImGui::SliderFloat3("Scale", g_scale, 0.1f, 3.0f);

    ImGui::Separator();
    ImGui::Text("Material (Task 1)");
    const char* materials[] = { "Texture 1", "Texture 2", "Texture 3" };
    ImGui::Combo("Select", &g.currentMaterial, materials, 3);

    ImGui::Separator();
    ImGui::Text("Weird Sampling (Task 2)");
    ImGui::Checkbox("Enable", &g_weirdSampling);
    if (g_weirdSampling) {
        ImGui::SliderFloat("Color Mod", &g_modColor, 0.0f, 1.0f);
    }

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;

    Mat4 S = scale(g_scale[0], g_scale[1], g_scale[2]);
    Mat4 R = mul(rotateZ(g_rot[2]), mul(rotateY(g_rot[1]), rotateX(g_rot[0])));
    Mat4 T = translate(g_pos[0], g_pos[1], g_pos[2]);
    Mat4 model = mul(T, mul(R, S));

    float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;

    UniformData u{};
    u.model = model;
    u.view = lookAt(0, 0, 3, 0, 0, 0, 0, 1, 0);
    if (g_projection == 0) u.proj = perspective(g_fov_deg * 3.14159265f / 180.0f, aspect, 0.1f, 100.0f);
    else { float hh = 2.0f, hw = hh * aspect; u.proj = ortho(-hw, hw, -hh, hh, 0.1f, 100.0f); }

    memcpy(g.uniform_mapped, &u, sizeof(u));

    VkCommandBuffer cb = fd.command_buffer;
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cb, &begin);

    VkClearValue clears[2] = {};
    clears[0].color = {{ 0.05f, 0.05f, 0.08f, 1.0f }};
    clears[1].depthStencil = { 1.0f, 0 };
    VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = ctx.render_pass, .framebuffer = fd.framebuffer, .renderArea = { .extent = ctx.swapchain_extent }, .clearValueCount = 2, .pClearValues = clears };
    vkCmdBeginRenderPass(cb, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport = { .x = 0, .y = 0, .width = (float)ctx.swapchain_extent.width, .height = (float)ctx.swapchain_extent.height, .minDepth = 0, .maxDepth = 1 };
    VkRect2D scissor = { .offset = {0,0}, .extent = ctx.swapchain_extent };
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &scissor);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.pipeline);

    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &g.vertex_buffer, &offset);
    vkCmdBindIndexBuffer(cb, g.index_buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.pipeline_layout, 0, 1, &g.descriptor_sets[g.currentMaterial], 0, nullptr);

    static double start_time = -1.0;
    static float time_accum = 0.0f;
    time_accum += 0.016f; 
    
    PushConstants pc = { time_accum, g_weirdSampling ? 1 : 0, g_modColor };
    vkCmdPushConstants(cb, g.pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

    vkCmdDrawIndexed(cb, g.index_count, 1, 0, 0, 0);

    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

}