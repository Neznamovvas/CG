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

constexpr uint32_t SHADOW_WIDTH = 2048;
constexpr uint32_t SHADOW_HEIGHT = 2048;

struct Mat4 { float m[16]; };

Mat4 identity() { Mat4 r{}; r.m[0]=r.m[5]=r.m[10]=r.m[15]=1.0f; return r; }

Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for(int c=0;c<4;++c) for(int rr=0;rr<4;++rr) {
        float s=0; for(int k=0;k<4;++k) s+=a.m[k*4+rr]*b.m[c*4+k]; r.m[c*4+rr]=s;
    }
    return r;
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

struct Vertex { float pos[3]; float normal[3]; float uv[2]; };

std::vector<Vertex> buildTruncatedTetrahedron(std::vector<uint32_t>& indices) {
    float s = 1.0f / sqrtf(3.0f);
    std::array<std::array<float,3>,4> tv = {{ {s, s, s}, {s,-s,-s}, {-s, s,-s}, {-s,-s, s} }};
    int neighbors[4][3] = {{1,2,3},{0,3,2},{0,1,3},{0,2,1}};
    auto normalize = [](std::array<float,3>& v){ float l = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); v[0]/=l; v[1]/=l; v[2]/=l; };
    int vidx[4][3]; std::vector<Vertex> vertices;
    
    for (int c = 0; c < 4; ++c) {
        for (int n = 0; n < 3; ++n) {
            int j = neighbors[c][n];
            std::array<float,3> p = { tv[c][0]+(tv[j][0]-tv[c][0])*(1.0f/3.0f), tv[c][1]+(tv[j][1]-tv[c][1])*(1.0f/3.0f), tv[c][2]+(tv[j][2]-tv[c][2])*(1.0f/3.0f) };
            normalize(p);
            vidx[c][n] = (int)vertices.size();
            float u = atan2f(p[2], p[0]) / (2.0f * 3.14159265f) + 0.5f;
            float v = asinf(p[1]) / 3.14159265f + 0.5f;
            vertices.push_back({{p[0], p[1], p[2]}, {p[0], p[1], p[2]}, {u, v}}); 
        }
    }
    
    for (int c = 0; c < 4; ++c) { indices.push_back(vidx[c][0]); indices.push_back(vidx[c][1]); indices.push_back(vidx[c][2]); }
    int faces[4][3] = {{0,1,2},{0,3,1},{0,2,3},{1,3,2}};
    for (int f = 0; f < 4; ++f) {
        int a = faces[f][0], b = faces[f][1], c = faces[f][2];
        auto nb = [&](int corner, int other) -> int { for (int n = 0; n < 3; ++n) if (neighbors[corner][n] == other) return vidx[corner][n]; return -1; };
        uint32_t hex[6] = { (uint32_t)nb(a,b), (uint32_t)nb(a,c), (uint32_t)nb(c,a), (uint32_t)nb(c,b), (uint32_t)nb(b,c), (uint32_t)nb(b,a) };
        for (int k = 1; k + 1 < 6; ++k) { indices.push_back(hex[0]); indices.push_back(hex[k]); indices.push_back(hex[k+1]); }
    }

    for (size_t i = 0; i < indices.size(); i += 3) {
        auto& p0 = vertices[indices[i]].pos;
        auto& p1 = vertices[indices[i+1]].pos;
        auto& p2 = vertices[indices[i+2]].pos;
        float e1[3] = { p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2] };
        float e2[3] = { p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2] };
        float n[3] = { e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0] };
        for (int k = 0; k < 3; ++k) {
            vertices[indices[i]].normal[k] += n[k];
            vertices[indices[i+1]].normal[k] += n[k];
            vertices[indices[i+2]].normal[k] += n[k];
        }
    }
    for (auto& v : vertices) {
        float l = sqrtf(v.normal[0]*v.normal[0] + v.normal[1]*v.normal[1] + v.normal[2]*v.normal[2]);
        if (l > 0.001f) { v.normal[0] /= l; v.normal[1] /= l; v.normal[2] /= l; }
    }
    return vertices;
}

std::vector<Vertex> buildPlane(std::vector<uint32_t>& indices) {
    std::vector<Vertex> vertices = {
        { {-5.0f, -1.5f, -5.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f} },
        { { 5.0f, -1.5f, -5.0f}, {0.0f, 1.0f, 0.0f}, {5.0f, 0.0f} },
        { { 5.0f, -1.5f,  5.0f}, {0.0f, 1.0f, 0.0f}, {5.0f, 5.0f} },
        { {-5.0f, -1.5f,  5.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 5.0f} },
    };
    indices = { 0, 1, 2, 2, 3, 0 };
    return vertices;
}

struct UniformData { Mat4 view; Mat4 proj; Mat4 model; };
struct ShadowUBO { Mat4 lightSpaceMatrix; Mat4 model; };

struct PushConstants {
    float time;
    int enableWeird;
    float modColor;
    float depthBias;
    float cameraPos[4];
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Mesh {
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation = VK_NULL_HANDLE;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VmaAllocation index_allocation = VK_NULL_HANDLE;
    uint32_t index_count = 0;
};

struct {
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> descriptor_sets;

    VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    VkDescriptorSetLayout shadow_descriptor_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet shadow_descriptor_set = VK_NULL_HANDLE;

    VkBuffer uniform_buffer = VK_NULL_HANDLE;
    VmaAllocation uniform_allocation = VK_NULL_HANDLE;
    void* uniform_mapped = nullptr;

    VkBuffer shadow_uniform_buffer = VK_NULL_HANDLE;
    VmaAllocation shadow_uniform_allocation = VK_NULL_HANDLE;
    void* shadow_uniform_mapped = nullptr;

    Mesh tetra_mesh;
    Mesh plane_mesh;

    std::vector<Texture> textures;
    VkSampler sampler = VK_NULL_HANDLE;
    int currentMaterial = 0;

    VkImage shadow_image = VK_NULL_HANDLE;
    VmaAllocation shadow_image_alloc = VK_NULL_HANDLE;
    VkImageView shadow_image_view = VK_NULL_HANDLE;
    VkSampler shadow_sampler = VK_NULL_HANDLE;
} g;

float g_pos[3] = {0, 0.5f, 0}; 
float g_rot[3] = {0, 0, 0};
float g_scale[3] = {1, 1, 1};
float g_lightDir[3] = {-0.4f, -1.0f, -0.4f}; // Свет сверху-слева
float g_lightSpaceSize = 5.0f;               // Плотнее охватываем сцену
bool g_weirdSampling = false;
float g_modColor = 0.3f;
double g_time = 0.0;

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

bool loadTexture(const char* path, Texture& tex) {
    auto& ctx = graphics::internal::context;
    int w, h, c;
    stbi_uc* pixels = stbi_load(path, &w, &h, &c, STBI_rgb_alpha);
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

void createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, Mesh& mesh) {
    auto& ctx = graphics::internal::context;
    VkDeviceSize v_sz = vertices.size() * sizeof(Vertex);
    VkDeviceSize i_sz = indices.size() * sizeof(uint32_t);

    VkBuffer v_staging; VmaAllocation v_staging_alloc;
    createBuffer(v_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, v_staging, v_staging_alloc);
    void* v_data; vmaMapMemory(ctx.allocator, v_staging_alloc, &v_data);
    memcpy(v_data, vertices.data(), (size_t)v_sz);
    vmaUnmapMemory(ctx.allocator, v_staging_alloc);
    createDeviceLocalBuffer(v_sz, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mesh.vertex_buffer, mesh.vertex_allocation);
    copyBuffer(v_staging, mesh.vertex_buffer, v_sz);
    vmaDestroyBuffer(ctx.allocator, v_staging, v_staging_alloc);

    VkBuffer i_staging; VmaAllocation i_staging_alloc;
    createBuffer(i_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, i_staging, i_staging_alloc);
    void* i_data; vmaMapMemory(ctx.allocator, i_staging_alloc, &i_data);
    memcpy(i_data, indices.data(), (size_t)i_sz);
    vmaUnmapMemory(ctx.allocator, i_staging_alloc);
    createDeviceLocalBuffer(i_sz, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mesh.index_buffer, mesh.index_allocation);
    copyBuffer(i_staging, mesh.index_buffer, i_sz);
    vmaDestroyBuffer(ctx.allocator, i_staging, i_staging_alloc);

    mesh.index_count = (uint32_t)indices.size();
}

}

bool initialize() {
    auto& ctx = graphics::internal::context;
    VkDevice dev = ctx.device;

    std::vector<uint32_t> tetra_indices, plane_indices;
    auto tetra_verts = buildTruncatedTetrahedron(tetra_indices);
    auto plane_verts = buildPlane(plane_indices);

    createMesh(tetra_verts, tetra_indices, g.tetra_mesh);
    createMesh(plane_verts, plane_indices, g.plane_mesh);

    createBuffer(sizeof(UniformData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, g.uniform_buffer, g.uniform_allocation, &g.uniform_mapped);
    createBuffer(sizeof(ShadowUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, g.shadow_uniform_buffer, g.shadow_uniform_allocation, &g.shadow_uniform_mapped);

    g.textures.resize(3);
    loadTexture("D:/learning/CG/Lab4/vulkan-starter-app/textures/albedo.png", g.textures[0]);
    loadTexture("D:/learning/CG/Lab4/vulkan-starter-app/textures/albedo2.jpg", g.textures[1]);
    loadTexture("D:/learning/CG/Lab4/vulkan-starter-app/textures/albedo3.jpg", g.textures[2]);

    VkSamplerCreateInfo samp_info = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT };
    vkCreateSampler(dev, &samp_info, nullptr, &g.sampler);

    VkImageCreateInfo shadow_img_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = {SHADOW_WIDTH, SHADOW_HEIGHT, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo img_alloc = {};
    img_alloc.usage = VMA_MEMORY_USAGE_AUTO;
    img_alloc.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    vmaCreateImage(ctx.allocator, &shadow_img_info, &img_alloc, &g.shadow_image, &g.shadow_image_alloc, nullptr);

    VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g.shadow_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
    };
    vkCreateImageView(dev, &view_info, nullptr, &g.shadow_image_view);

    VkSamplerCreateInfo shadow_samp_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    vkCreateSampler(dev, &shadow_samp_info, nullptr, &g.shadow_sampler);

    VkDescriptorPoolSize pool_sizes[] = { {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 10}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 10} };
    VkDescriptorPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 5, .poolSizeCount = 2, .pPoolSizes = pool_sizes };
    vkCreateDescriptorPool(dev, &pool_info, nullptr, &g.descriptor_pool);

    {
        VkDescriptorSetLayoutBinding bindings[4] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        VkDescriptorSetLayoutCreateInfo layout_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = bindings };
        vkCreateDescriptorSetLayout(dev, &layout_info, nullptr, &g.descriptor_set_layout);

        g.descriptor_sets.resize(3);
        for (int i=0; i<3; ++i) {
            VkDescriptorSetAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g.descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &g.descriptor_set_layout };
            vkAllocateDescriptorSets(dev, &ai, &g.descriptor_sets[i]);

            VkDescriptorBufferInfo ubo_info = { .buffer = g.uniform_buffer, .offset = 0, .range = sizeof(UniformData) };
            VkDescriptorBufferInfo shadow_ubo_info = { .buffer = g.shadow_uniform_buffer, .offset = 0, .range = sizeof(ShadowUBO) };
            VkDescriptorImageInfo tex_info = { .sampler = g.sampler, .imageView = g.textures[i].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo shadow_info = { .sampler = g.shadow_sampler, .imageView = g.shadow_image_view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };

            VkWriteDescriptorSet writes[4] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ubo_info },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &shadow_ubo_info },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &tex_info },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.descriptor_sets[i], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &shadow_info },
            };
            vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
        }
    }

    {
        VkDescriptorSetLayoutBinding bindings[1] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
        };
        VkDescriptorSetLayoutCreateInfo layout_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = bindings };
        vkCreateDescriptorSetLayout(dev, &layout_info, nullptr, &g.shadow_descriptor_set_layout);

        VkDescriptorSetAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g.descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &g.shadow_descriptor_set_layout };
        vkAllocateDescriptorSets(dev, &ai, &g.shadow_descriptor_set);

        VkDescriptorBufferInfo buf_info = { .buffer = g.shadow_uniform_buffer, .offset = 0, .range = sizeof(ShadowUBO) };
        VkWriteDescriptorSet write = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.shadow_descriptor_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &buf_info };
        vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    }

    auto vert = createShaderModuleFromFile(dev, "D:/learning/CG/Lab4/vulkan-starter-app/shaders/shader.vert.spv");
    auto frag = createShaderModuleFromFile(dev, "D:/learning/CG/Lab4/vulkan-starter-app/shaders/shader.frag.spv");
    auto shadow_vert = createShaderModuleFromFile(dev, "D:/learning/CG/Lab4/vulkan-starter-app/shaders/shader_shadow.vert.spv");
    auto shadow_frag = createShaderModuleFromFile(dev, "D:/learning/CG/Lab4/vulkan-starter-app/shaders/shader_shadow.frag.spv");

    VkPushConstantRange push_range = { .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(PushConstants) };

    {
        VkPipelineLayoutCreateInfo info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g.descriptor_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push_range };
        vkCreatePipelineLayout(dev, &info, nullptr, &g.pipeline_layout);
    }

    {
        VkPipelineLayoutCreateInfo info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g.shadow_descriptor_set_layout };
        vkCreatePipelineLayout(dev, &info, nullptr, &g.shadow_pipeline_layout);
    }

    VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn_state = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dyn };
    
    VkVertexInputBindingDescription binding_desc = { .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription attr_descs[3] = { 
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, pos) }, 
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, uv) } 
    };
    VkPipelineVertexInputStateCreateInfo vi = { 
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, 
        .vertexBindingDescriptionCount = 1, 
        .pVertexBindingDescriptions = &binding_desc, 
        .vertexAttributeDescriptionCount = 3, 
        .pVertexAttributeDescriptions = attr_descs 
    };

    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
    
    VkPipelineRasterizationStateCreateInfo rs_main = { 
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, 
        .polygonMode = VK_POLYGON_MODE_FILL, 
        .cullMode = VK_CULL_MODE_NONE, 
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, 
        .lineWidth = 1.0f 
    };
    
    VkPipelineRasterizationStateCreateInfo rs_shadow = { 
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, 
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL, 
        .cullMode = VK_CULL_MODE_NONE, 
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, 
        .depthBiasEnable = VK_TRUE, 
        .depthBiasConstantFactor = 1.0f,
        .depthBiasSlopeFactor = 1.5f,
        .lineWidth = 1.0f 
    };

    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL };
    VkPipelineColorBlendAttachmentState cba = { .blendEnable = VK_FALSE, .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };

    {
        VkPipelineShaderStageCreateInfo stages[] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
        };
        VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages,
            .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs_main,
            .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dyn_state,
            .layout = g.pipeline_layout, .renderPass = ctx.render_pass, .subpass = 0,
        };
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &g.pipeline);
    }

    {
        VkPipelineShaderStageCreateInfo stages[] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = shadow_vert, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = shadow_frag, .pName = "main" },
        };
        VkPipelineRenderingCreateInfo rendering_info = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 0, .pColorAttachmentFormats = nullptr,
            .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
        };
        VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering_info,
            .stageCount = 2, .pStages = stages,
            .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs_shadow,
            .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dyn_state,
            .layout = g.shadow_pipeline_layout, .renderPass = VK_NULL_HANDLE,
        };
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &g.shadow_pipeline);
    }

    vkDestroyShaderModule(dev, vert, nullptr); vkDestroyShaderModule(dev, frag, nullptr);
    vkDestroyShaderModule(dev, shadow_vert, nullptr); vkDestroyShaderModule(dev, shadow_frag, nullptr);

    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    if (ctx.device) vkDeviceWaitIdle(ctx.device);

    if (g.pipeline) vkDestroyPipeline(ctx.device, g.pipeline, nullptr);
    if (g.pipeline_layout) vkDestroyPipelineLayout(ctx.device, g.pipeline_layout, nullptr);
    if (g.shadow_pipeline) vkDestroyPipeline(ctx.device, g.shadow_pipeline, nullptr);
    if (g.shadow_pipeline_layout) vkDestroyPipelineLayout(ctx.device, g.shadow_pipeline_layout, nullptr);
    if (g.descriptor_pool) vkDestroyDescriptorPool(ctx.device, g.descriptor_pool, nullptr);
    if (g.descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, g.descriptor_set_layout, nullptr);
    if (g.shadow_descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, g.shadow_descriptor_set_layout, nullptr);
    if (g.sampler) vkDestroySampler(ctx.device, g.sampler, nullptr);
    if (g.shadow_sampler) vkDestroySampler(ctx.device, g.shadow_sampler, nullptr);

    for (auto& tex : g.textures) {
        if (tex.view) vkDestroyImageView(ctx.device, tex.view, nullptr);
        if (tex.image) vmaDestroyImage(ctx.allocator, tex.image, tex.allocation);
    }
    g.textures.clear();

    if (g.shadow_image_view) vkDestroyImageView(ctx.device, g.shadow_image_view, nullptr);
    if (g.shadow_image) vmaDestroyImage(ctx.allocator, g.shadow_image, g.shadow_image_alloc);

    if (g.uniform_buffer) vmaDestroyBuffer(ctx.allocator, g.uniform_buffer, g.uniform_allocation);
    if (g.shadow_uniform_buffer) vmaDestroyBuffer(ctx.allocator, g.shadow_uniform_buffer, g.shadow_uniform_allocation);
    if (g.tetra_mesh.vertex_buffer) vmaDestroyBuffer(ctx.allocator, g.tetra_mesh.vertex_buffer, g.tetra_mesh.vertex_allocation);
    if (g.tetra_mesh.index_buffer) vmaDestroyBuffer(ctx.allocator, g.tetra_mesh.index_buffer, g.tetra_mesh.index_allocation);
    if (g.plane_mesh.vertex_buffer) vmaDestroyBuffer(ctx.allocator, g.plane_mesh.vertex_buffer, g.plane_mesh.vertex_allocation);
    if (g.plane_mesh.index_buffer) vmaDestroyBuffer(ctx.allocator, g.plane_mesh.index_buffer, g.plane_mesh.index_allocation);
}

void update(double time) {
    g_time = time;
    ImGui::Begin("Controls");

    ImGui::Text("Light (Sun) Settings");
    ImGui::SliderFloat3("Direction", g_lightDir, -1.0f, 1.0f);
    ImGui::SliderFloat("Ortho Size", &g_lightSpaceSize, 1.0f, 20.0f);

    ImGui::Separator();
    ImGui::Text("Object");
    ImGui::SliderFloat3("Position", g_pos, -3.0f, 3.0f);
    ImGui::SliderFloat3("Rotation", g_rot, -3.14159f, 3.14159f);
    ImGui::SliderFloat3("Scale", g_scale, 0.1f, 3.0f);

    ImGui::Separator();
    ImGui::Text("Material");
    const char* mats[] = { "Texture 1", "Texture 2", "Texture 3" };
    ImGui::Combo("Select", &g.currentMaterial, mats, 3);

    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;
    VkCommandBuffer cb = fd.command_buffer;
    VkDeviceSize zero_offset = 0;

    float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
    Mat4 model = mul(translate(g_pos[0], g_pos[1], g_pos[2]), mul(rotateZ(g_rot[2]), mul(rotateY(g_rot[1]), mul(rotateX(g_rot[0]), scale(g_scale[0], g_scale[1], g_scale[2])))));
    
    // Камера смотрит сверху-спереди, чтобы видеть пол и тень
    Mat4 view = lookAt(0.0f, 2.5f, 6.0f, 
                       0.0f, 0.0f, 0.0f, 
                       0.0f, 1.0f, 0.0f);
                       
    Mat4 proj = perspective(45.0f * 3.14159265f / 180.0f, aspect, 0.1f, 100.0f);

    float s = g_lightSpaceSize;
    Mat4 lightProj = ortho(-s, s, -s, s, 0.1f, 50.0f);
    
    float upX = 0.0f, upY = 1.0f, upZ = 0.0f;
    if (fabsf(g_lightDir[0]) < 0.001f && fabsf(g_lightDir[2]) < 0.001f) {
        upY = 0.0f; upZ = 1.0f;
    }
    Mat4 lightView = lookAt(g_lightDir[0] * 10.0f, g_lightDir[1] * 10.0f, g_lightDir[2] * 10.0f, 
                            0, 0, 0, 
                            upX, upY, upZ);
    Mat4 lightSpaceMatrix = mul(lightProj, lightView);

    UniformData ubo = { view, proj, model };
    memcpy(g.uniform_mapped, &ubo, sizeof(ubo));

    ShadowUBO shadow_ubo = { lightSpaceMatrix, model };
    memcpy(g.shadow_uniform_mapped, &shadow_ubo, sizeof(shadow_ubo));

    VkCommandBufferBeginInfo begin_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cb, &begin_info);

    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = g.shadow_image,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkRenderingAttachmentInfo depth_attach = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = g.shadow_image_view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = { .depthStencil = {1.0f, 0} },
    };
    VkRenderingInfo rendering_info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = { {0,0}, {SHADOW_WIDTH, SHADOW_HEIGHT} },
        .layerCount = 1,
        .colorAttachmentCount = 0,
        .pDepthAttachment = &depth_attach,
    };

    vkCmdBeginRendering(cb, &rendering_info);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.shadow_pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.shadow_pipeline_layout, 0, 1, &g.shadow_descriptor_set, 0, nullptr);

    VkViewport vp_shadow = { 0, 0, (float)SHADOW_WIDTH, (float)SHADOW_HEIGHT, 0, 1 };
    vkCmdSetViewport(cb, 0, 1, &vp_shadow);
    VkRect2D sc_shadow = { {0,0}, {SHADOW_WIDTH, SHADOW_HEIGHT} };
    vkCmdSetScissor(cb, 0, 1, &sc_shadow);

    vkCmdBindVertexBuffers(cb, 0, 1, &g.tetra_mesh.vertex_buffer, &zero_offset);
    vkCmdBindIndexBuffer(cb, g.tetra_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cb, g.tetra_mesh.index_count, 1, 0, 0, 0);

    vkCmdBindVertexBuffers(cb, 0, 1, &g.plane_mesh.vertex_buffer, &zero_offset);
    vkCmdBindIndexBuffer(cb, g.plane_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cb, g.plane_mesh.index_count, 1, 0, 0, 0);

    vkCmdEndRendering(cb);

    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkClearValue clears[2] = {}; clears[0].color = {{0.05f, 0.05f, 0.08f, 1.0f}}; clears[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = ctx.render_pass, .framebuffer = fd.framebuffer, .renderArea = { .extent = ctx.swapchain_extent }, .clearValueCount = 2, .pClearValues = clears };
    vkCmdBeginRenderPass(cb, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp_main = { 0, 0, (float)ctx.swapchain_extent.width, (float)ctx.swapchain_extent.height, 0, 1 };
    vkCmdSetViewport(cb, 0, 1, &vp_main);
    VkRect2D sc_main = { {0,0}, ctx.swapchain_extent };
    vkCmdSetScissor(cb, 0, 1, &sc_main);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g.pipeline_layout, 0, 1, &g.descriptor_sets[g.currentMaterial], 0, nullptr);

    PushConstants pc = { (float)g_time, 0, 0.0f, 0.0f }; 
    pc.cameraPos[0] = 0.0f; pc.cameraPos[1] = 2.5f; pc.cameraPos[2] = 6.0f; pc.cameraPos[3] = 1.0f;
    vkCmdPushConstants(cb, g.pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

    vkCmdBindVertexBuffers(cb, 0, 1, &g.tetra_mesh.vertex_buffer, &zero_offset);
    vkCmdBindIndexBuffer(cb, g.tetra_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cb, g.tetra_mesh.index_count, 1, 0, 0, 0);

    vkCmdBindVertexBuffers(cb, 0, 1, &g.plane_mesh.vertex_buffer, &zero_offset);
    vkCmdBindIndexBuffer(cb, g.plane_mesh.index_buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cb, g.plane_mesh.index_count, 1, 0, 0, 0);

    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

}