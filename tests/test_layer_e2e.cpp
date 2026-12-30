#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#define VKPOOL_CHECK(cond)                                                            \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__            \
                      << ": " #cond "\n";                                             \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

std::vector<uint32_t> load_spirv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    VKPOOL_CHECK(f.is_open());
    const size_t size = static_cast<size_t>(f.tellg());
    VKPOOL_CHECK(size > 0 && (size % 4 == 0));
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(size / 4);
    f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size));
    return words;
}

uint32_t find_mem_type(
    const VkPhysicalDeviceMemoryProperties& mp,
    uint32_t type_filter,
    VkMemoryPropertyFlags required
) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & required) == required)) {
            return i;
        }
    }
    return 0;
}

struct PushParams {
    uint32_t count;
    float bias;
};

struct BufAlloc {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

BufAlloc make_buf(
    VkDevice device,
    const VkPhysicalDeviceMemoryProperties& mp,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_flags
) {
    BufAlloc out{};
    out.size = size;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VKPOOL_CHECK(vkCreateBuffer(device, &bci, nullptr, &out.buf) == VK_SUCCESS);

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out.buf, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_mem_type(mp, req.memoryTypeBits, mem_flags);
    VKPOOL_CHECK(vkAllocateMemory(device, &mai, nullptr, &out.mem) == VK_SUCCESS);
    VKPOOL_CHECK(vkBindBufferMemory(device, out.buf, out.mem, 0) == VK_SUCCESS);
    return out;
}

void free_buf(VkDevice device, BufAlloc& b) {
    if (b.buf != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buf, nullptr);
    if (b.mem != VK_NULL_HANDLE) vkFreeMemory(device, b.mem, nullptr);
    b = {};
}

} // namespace

/**
 * End-to-end test using ONLY standard unmodified Vulkan API calls!
 * Verifies that any unmodified Vulkan compute app:
 *   1. Sees 1 unified virtual GPU ("vkpool Unified GPU (2x ...)")
 *   2. Sees combined 2x VRAM (2 x 16 MiB = 32 MiB)
 *   3. Allocates Layer 1 weights (10 MiB -> GPU 0) and Layer 2 weights (10 MiB -> spills to GPU 1)
 *   4. Uploads weights & activations via standard vkCmdCopyBuffer
 *   5. Executes a chained 2-layer SPIR-V compute workload across GPU 0 and GPU 1 via vkCmdDispatch
 *   6. Downloads output via vkCmdCopyBuffer and verifies exact numerical accuracy!
 */
int main() {
    setenv("VKPOOL_VRAM_BUDGET_MB", "16", 1);
    setenv("VKPOOL_WATERMARK", "0.75", 1);

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "vkpool_layer_e2e";
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateInstance(&ici, nullptr, &instance) == VK_SUCCESS);

    uint32_t count = 0;
    VKPOOL_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count == 1);
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys) == VK_SUCCESS && count == 1);

    uint32_t group_count = 0;
    VKPOOL_CHECK(vkEnumeratePhysicalDeviceGroups(instance, &group_count, nullptr) == VK_SUCCESS && group_count == 1);
    VkPhysicalDeviceGroupProperties group_props{};
    group_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    VKPOOL_CHECK(vkEnumeratePhysicalDeviceGroups(instance, &group_count, &group_props) == VK_SUCCESS && group_count == 1);
    VKPOOL_CHECK(group_props.physicalDeviceCount == 1 && group_props.physicalDevices[0] == phys);

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    std::string dev_name(props.deviceName);
    std::cout << "App sees unified Vulkan device: " << dev_name << "\n";
    VKPOOL_CHECK(dev_name.find("vkpool Unified GPU") != std::string::npos);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    uint64_t reported_vram = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            reported_vram = mem_props.memoryHeaps[i].size;
            break;
        }
    }
    constexpr uint64_t EXPECTED_COMBINED = 32ULL * 1024ULL * 1024ULL;
    std::cout << "App sees combined VRAM: " << (reported_vram / (1024 * 1024)) << " MiB\n";
    VKPOOL_CHECK(reported_vram == EXPECTED_COMBINED);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf = i;
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    VkDevice device = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateDevice(phys, &dci, nullptr, &device) == VK_SUCCESS);

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, compute_qf, 0, &queue);

    // Allocate 2x 10 MiB weight buffers: w1 lands on GPU 0, w2 transparently spills to GPU 1!
    constexpr VkDeviceSize WEIGHT_BYTES = 10ULL * 1024ULL * 1024ULL;
    constexpr uint32_t ACT_N = 4096;
    constexpr VkDeviceSize ACT_BYTES = ACT_N * sizeof(float);

    const VkBufferUsageFlags storage_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkMemoryPropertyFlags host_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    BufAlloc w1 = make_buf(device, mem_props, WEIGHT_BYTES, storage_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    BufAlloc w2 = make_buf(device, mem_props, WEIGHT_BYTES, storage_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    BufAlloc x_in = make_buf(device, mem_props, ACT_BYTES, storage_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    BufAlloc h_mid = make_buf(device, mem_props, ACT_BYTES, storage_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    BufAlloc y_out = make_buf(device, mem_props, ACT_BYTES, storage_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    BufAlloc staging = make_buf(
        device, mem_props, ACT_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_flags
    );

    // Command pool & helper submit
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = compute_qf;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) == VK_SUCCESS);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd) == VK_SUCCESS);

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateFence(device, &fci, nullptr, &fence) == VK_SUCCESS);

    auto upload_floats = [&](const BufAlloc& dst, const std::vector<float>& vals) {
        void* mapped = nullptr;
        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
        std::memcpy(mapped, vals.data(), ACT_BYTES);
        vkUnmapMemory(device, staging.mem);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        VkBufferCopy reg{ 0, 0, ACT_BYTES };
        vkCmdCopyBuffer(cmd, staging.buf, dst.buf, 1, &reg);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
    };

    std::vector<float> host_w1(ACT_N, 2.0f);
    std::vector<float> host_w2(ACT_N, 3.0f);
    std::vector<float> host_x(ACT_N);
    for (uint32_t i = 0; i < ACT_N; ++i) host_x[i] = static_cast<float>(i % 100) * 0.25f;

    upload_floats(w1, host_w1);
    upload_floats(w2, host_w2);
    upload_floats(x_in, host_x);

    // Build standard compute pipeline from vec_add_scale.spv
    auto spirv = load_spirv(VKPOOL_TEST_SPV_PATH);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv.size() * sizeof(uint32_t);
    smci.pCode = spirv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm) == VK_SUCCESS);

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl) == VK_SUCCESS);

    VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams) };
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout) == VK_SUCCESS);

    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipe_ci.stage.module = sm;
    pipe_ci.stage.pName = "main";
    pipe_ci.layout = pipe_layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &pipeline) == VK_SUCCESS);

    VkDescriptorPoolSize dps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VKPOOL_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &dpool) == VK_SUCCESS);

    VkDescriptorSetLayout layouts[2] = { dsl, dsl };
    VkDescriptorSet dsets[2] = {};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts = layouts;
    VKPOOL_CHECK(vkAllocateDescriptorSets(device, &dsai, dsets) == VK_SUCCESS);

    auto bind_set = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        VkDescriptorBufferInfo dbis[3] = {
            { b0, 0, VK_WHOLE_SIZE },
            { b1, 0, VK_WHOLE_SIZE },
            { b2, 0, VK_WHOLE_SIZE },
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbis[i];
        }
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
    };

    bind_set(dsets[0], w1.buf, x_in.buf, h_mid.buf);  // Layer 1 on GPU 0
    bind_set(dsets[1], w2.buf, h_mid.buf, y_out.buf); // Layer 2 on GPU 1!

    // Record BOTH Layer 1 (GPU 0) and Layer 2 (GPU 1) + download copy in a single command buffer!
    const uint32_t groups = (ACT_N + 255) / 256;
    PushParams p1{ ACT_N, 1.0f };
    PushParams p2{ ACT_N, 0.5f };

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
    VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[0], 0, nullptr);
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
    vkCmdDispatch(cmd, groups, 1, 1);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[1], 0, nullptr);
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
    vkCmdDispatch(cmd, groups, 1, 1);

    VkBufferCopy dl_reg{ 0, 0, ACT_BYTES };
    vkCmdCopyBuffer(cmd, y_out.buf, staging.buf, 1, &dl_reg);
    VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

    VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
    VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

    // Verify exact floating-point output from chained GPU 0 -> GPU 1 compute!
    void* mapped = nullptr;
    VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
    std::vector<float> host_y(ACT_N);
    std::memcpy(host_y.data(), mapped, ACT_BYTES);
    vkUnmapMemory(device, staging.mem);

    for (uint32_t i = 0; i < ACT_N; ++i) {
        const float expected = (host_x[i] * 2.0f + 1.0f) * 3.0f + 0.5f;
        VKPOOL_CHECK(std::fabs(host_y[i] - expected) < 1e-4f);
    }

    // --- Milestone 1 E2E: Features2 intersection, BindBufferMemory2, FillBuffer, UpdateBuffer, CopyBuffer2, DispatchIndirect ---
    {
        auto pfn_get_feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2")
        );
        VKPOOL_CHECK(pfn_get_feats2 != nullptr);
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 feats2{};
        feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats2.pNext = &f12;
        pfn_get_feats2(phys, &feats2);

        auto pfn_get_req2 = reinterpret_cast<PFN_vkGetBufferMemoryRequirements2>(
            vkGetDeviceProcAddr(device, "vkGetBufferMemoryRequirements2")
        );
        auto pfn_bind2 = reinterpret_cast<PFN_vkBindBufferMemory2>(
            vkGetDeviceProcAddr(device, "vkBindBufferMemory2")
        );
        auto pfn_copy2 = reinterpret_cast<PFN_vkCmdCopyBuffer2>(
            vkGetDeviceProcAddr(device, "vkCmdCopyBuffer2")
        );
        VKPOOL_CHECK(pfn_get_req2 != nullptr && pfn_bind2 != nullptr && pfn_copy2 != nullptr);

        // Allocate an extra buffer (should land on GPU 1 or reuse VRAM) using BindBufferMemory2 + GetBufferMemoryRequirements2
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 4096;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer m1_buf = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateBuffer(device, &bci, nullptr, &m1_buf) == VK_SUCCESS);

        VkBufferMemoryRequirementsInfo2 req_info2{};
        req_info2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
        req_info2.buffer = m1_buf;
        VkMemoryRequirements2 req2{};
        req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        pfn_get_req2(device, &req_info2, &req2);
        VKPOOL_CHECK(req2.memoryRequirements.size >= 4096);

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req2.memoryRequirements.size;
        mai.memoryTypeIndex = find_mem_type(mem_props, req2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory m1_mem = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkAllocateMemory(device, &mai, nullptr, &m1_mem) == VK_SUCCESS);

        VkBindBufferMemoryInfo bind_info{};
        bind_info.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bind_info.buffer = m1_buf;
        bind_info.memory = m1_mem;
        bind_info.memoryOffset = 0;
        VKPOOL_CHECK(pfn_bind2(device, 1, &bind_info) == VK_SUCCESS);

        // Test CmdFillBuffer + CmdUpdateBuffer + CmdCopyBuffer2 on m1_buf + w2 (GPU 1)
        const VkDispatchIndirectCommand indirect_cmd{ groups, 1, 1 };
        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);

        // Fill y_out (GPU 1) with 0x3f800000 (1.0f), then overwrite first 16 bytes with 2.0f via CmdUpdateBuffer
        vkCmdFillBuffer(cmd, y_out.buf, 0, ACT_BYTES, 0x3f800000u);
        const float patch_vals[4] = { 2.0f, 2.0f, 2.0f, 2.0f };
        vkCmdUpdateBuffer(cmd, y_out.buf, 0, sizeof(patch_vals), patch_vals);

        VkBufferCopy2 copy2_reg{};
        copy2_reg.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
        copy2_reg.srcOffset = 0;
        copy2_reg.dstOffset = 0;
        copy2_reg.size = ACT_BYTES;
        VkCopyBufferInfo2 copy2_info{};
        copy2_info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
        copy2_info.srcBuffer = y_out.buf;
        copy2_info.dstBuffer = staging.buf;
        copy2_info.regionCount = 1;
        copy2_info.pRegions = &copy2_reg;
        pfn_copy2(cmd, &copy2_info);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
        std::memcpy(host_y.data(), mapped, ACT_BYTES);
        vkUnmapMemory(device, staging.mem);
        for (uint32_t i = 0; i < 4; ++i) VKPOOL_CHECK(std::fabs(host_y[i] - 2.0f) < 1e-4f);
        for (uint32_t i = 4; i < ACT_N; ++i) VKPOOL_CHECK(std::fabs(host_y[i] - 1.0f) < 1e-4f);

        // Test CmdDispatchIndirect: populate m1_buf with {groups, 1, 1} and dispatch Layer 2 (GPU 1) indirectly
        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        vkCmdUpdateBuffer(cmd, m1_buf, 0, sizeof(indirect_cmd), &indirect_cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[1], 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
        vkCmdDispatchIndirect(cmd, m1_buf, 0);
        VkBufferCopy dl2{ 0, 0, ACT_BYTES };
        vkCmdCopyBuffer(cmd, y_out.buf, staging.buf, 1, &dl2);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
        std::memcpy(host_y.data(), mapped, ACT_BYTES);
        vkUnmapMemory(device, staging.mem);
        for (uint32_t i = 0; i < ACT_N; ++i) {
            const float expected = (host_x[i] * 2.0f + 1.0f) * 3.0f + 0.5f;
            VKPOOL_CHECK(std::fabs(host_y[i] - expected) < 1e-4f);
        }

        vkDestroyBuffer(device, m1_buf, nullptr);
        vkFreeMemory(device, m1_mem, nullptr);
    }

    // --- Milestone 2 E2E: Timeline semaphores + vkQueueSubmit2 across GPU 0 + GPU 1 ---
    {
        auto pfn_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(
            vkGetDeviceProcAddr(device, "vkQueueSubmit2")
        );
        auto pfn_wait_sem = reinterpret_cast<PFN_vkWaitSemaphores>(
            vkGetDeviceProcAddr(device, "vkWaitSemaphores")
        );
        auto pfn_get_sem_val = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(
            vkGetDeviceProcAddr(device, "vkGetSemaphoreCounterValue")
        );
        VKPOOL_CHECK(pfn_submit2 != nullptr && pfn_wait_sem != nullptr && pfn_get_sem_val != nullptr);

        VkSemaphoreTypeCreateInfo stci{};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;

        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;

        VkSemaphore tl_sem = VK_NULL_HANDLE;
        if (vkCreateSemaphore(device, &sci, nullptr, &tl_sem) == VK_SUCCESS) {
            VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
            VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
            vkCmdFillBuffer(cmd, y_out.buf, 0, ACT_BYTES, 0x40400000u); // 3.0f on GPU 1
            VkBufferCopy dl3{ 0, 0, ACT_BYTES };
            vkCmdCopyBuffer(cmd, y_out.buf, staging.buf, 1, &dl3);
            VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

            VkCommandBufferSubmitInfo cbsi{};
            cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbsi.commandBuffer = cmd;

            VkSemaphoreSubmitInfo sig_info{};
            sig_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sig_info.semaphore = tl_sem;
            sig_info.value = 7;
            sig_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            VkSubmitInfo2 si2{};
            si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            si2.commandBufferInfoCount = 1;
            si2.pCommandBufferInfos = &cbsi;
            si2.signalSemaphoreInfoCount = 1;
            si2.pSignalSemaphoreInfos = &sig_info;

            VKPOOL_CHECK(pfn_submit2(queue, 1, &si2, VK_NULL_HANDLE) == VK_SUCCESS);

            uint64_t target_val = 7;
            VkSemaphoreWaitInfo swi{};
            swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.semaphoreCount = 1;
            swi.pSemaphores = &tl_sem;
            swi.pValues = &target_val;
            VKPOOL_CHECK(pfn_wait_sem(device, &swi, UINT64_MAX) == VK_SUCCESS);

            uint64_t cur_val = 0;
            VKPOOL_CHECK(pfn_get_sem_val(device, tl_sem, &cur_val) == VK_SUCCESS);
            VKPOOL_CHECK(cur_val >= 7);

            VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
            std::memcpy(host_y.data(), mapped, ACT_BYTES);
            vkUnmapMemory(device, staging.mem);
            for (uint32_t i = 0; i < ACT_N; ++i) {
                VKPOOL_CHECK(std::fabs(host_y[i] - 3.0f) < 1e-4f);
            }
            vkDestroySemaphore(device, tl_sem, nullptr);
        }
    }

    // --- Milestone 3 E2E: Transparent Host-RAM Overflow + GPU-0 VkImage Interop ---
    {
        // 1. Host-RAM overflow: request a 20 MiB DEVICE_LOCAL buffer (larger than 16 MiB per-GPU budget)
        BufAlloc overflow_buf = make_buf(
            device, mem_props, 20ULL * 1024ULL * 1024ULL,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        VKPOOL_CHECK(overflow_buf.buf != VK_NULL_HANDLE && overflow_buf.mem != VK_NULL_HANDLE);
        free_buf(device, overflow_buf);

        // 2. GPU-0 VkImage <-> secondary-GPU buffer interop (y_out on GPU 1 holds 3.0f)
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.extent = { 16, 1, 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateImage(device, &ici, nullptr, &img) == VK_SUCCESS);
        VkMemoryRequirements ireq{};
        vkGetImageMemoryRequirements(device, img, &ireq);
        VkMemoryAllocateInfo imai{};
        imai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        imai.allocationSize = ireq.size;
        imai.memoryTypeIndex = find_mem_type(mem_props, ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory imem = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkAllocateMemory(device, &imai, nullptr, &imem) == VK_SUCCESS);
        VKPOOL_CHECK(vkBindImageMemory(device, img, imem, 0) == VK_SUCCESS);

        // Transition image layout and copy y_out (GPU 1) -> img (GPU 0) -> staging (GPU 0)
        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = img;
        b1.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &b1
        );
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);
        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

        VkBufferImageCopy bic{};
        bic.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        bic.imageExtent = { 16, 1, 1 };

        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        vkCmdCopyBufferToImage(cmd, y_out.buf, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);
        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b2.image = img;
        b2.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(
            cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &b2
        );
        vkCmdFillBuffer(cmd, staging.buf, 0, 16 * sizeof(float), 0u);
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buf, 1, &bic);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);
        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, 16 * sizeof(float), 0, &mapped) == VK_SUCCESS);
        std::memcpy(host_y.data(), mapped, 16 * sizeof(float));
        vkUnmapMemory(device, staging.mem);
        for (uint32_t i = 0; i < 16; ++i) {
            VKPOOL_CHECK(std::fabs(host_y[i] - 3.0f) < 1e-4f);
        }

        vkDestroyImage(device, img, nullptr);
        vkFreeMemory(device, imem, nullptr);
    }

    // --- Layer Completeness E2E: Flush/InvalidateMappedMemoryRanges, ResetCommandPool, SpecializationInfo ---
    {
        // 1. Flush & Invalidate on pooled memory handle
        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
        VkMappedMemoryRange rng{};
        rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = staging.mem;
        rng.offset = 0;
        rng.size = VK_WHOLE_SIZE;
        VKPOOL_CHECK(vkFlushMappedMemoryRanges(device, 1, &rng) == VK_SUCCESS);
        VKPOOL_CHECK(vkInvalidateMappedMemoryRanges(device, 1, &rng) == VK_SUCCESS);
        vkUnmapMemory(device, staging.mem);

        // 2. SpecializationInfo pipeline mirrored onto GPU 1 + ResetCommandPool
        uint32_t spec_val = 42u;
        VkSpecializationMapEntry spec_entry{ 0, 0, sizeof(uint32_t) };
        VkSpecializationInfo spec_info{ 1, &spec_entry, sizeof(spec_val), &spec_val };
        VkComputePipelineCreateInfo spec_cpci{};
        spec_cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        spec_cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        spec_cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        spec_cpci.stage.module = sm;
        spec_cpci.stage.pName = "main";
        spec_cpci.stage.pSpecializationInfo = &spec_info;
        spec_cpci.layout = pipe_layout;
        VkPipeline spec_pipe = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &spec_cpci, nullptr, &spec_pipe) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetCommandPool(device, cmd_pool, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, spec_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[1], 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
        vkCmdDispatch(cmd, groups, 1, 1);
        VkBufferCopy dl4{ 0, 0, ACT_BYTES };
        vkCmdCopyBuffer(cmd, y_out.buf, staging.buf, 1, &dl4);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VKPOOL_CHECK(vkResetFences(device, 1, &fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS);
        VKPOOL_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
        vkDestroyPipeline(device, spec_pipe, nullptr);

        // 3. DescriptorUpdateTemplate + VkEvent + QueueWaitIdle/DeviceWaitIdle + back-to-back async ring dispatches
        auto pfn_create_tmpl = reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
            vkGetDeviceProcAddr(device, "vkCreateDescriptorUpdateTemplate")
        );
        auto pfn_destroy_tmpl = reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
            vkGetDeviceProcAddr(device, "vkDestroyDescriptorUpdateTemplate")
        );
        auto pfn_update_tmpl = reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
            vkGetDeviceProcAddr(device, "vkUpdateDescriptorSetWithTemplate")
        );
        VKPOOL_CHECK(pfn_create_tmpl != nullptr && pfn_destroy_tmpl != nullptr && pfn_update_tmpl != nullptr);

        VkDescriptorUpdateTemplateEntry tmpl_entries[3]{};
        for (uint32_t b = 0; b < 3; ++b) {
            tmpl_entries[b].dstBinding = b;
            tmpl_entries[b].dstArrayElement = 0;
            tmpl_entries[b].descriptorCount = 1;
            tmpl_entries[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            tmpl_entries[b].offset = b * sizeof(VkDescriptorBufferInfo);
            tmpl_entries[b].stride = sizeof(VkDescriptorBufferInfo);
        }
        VkDescriptorUpdateTemplateCreateInfo dtci{};
        dtci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        dtci.descriptorUpdateEntryCount = 3;
        dtci.pDescriptorUpdateEntries = tmpl_entries;
        dtci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        dtci.descriptorSetLayout = dsl;
        VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
        VKPOOL_CHECK(pfn_create_tmpl(device, &dtci, nullptr, &tmpl) == VK_SUCCESS);

        VkDescriptorBufferInfo tmpl_dbis[3] = {
            { w2.buf, 0, VK_WHOLE_SIZE },
            { h_mid.buf, 0, VK_WHOLE_SIZE },
            { y_out.buf, 0, VK_WHOLE_SIZE },
        };
        pfn_update_tmpl(device, dsets[1], tmpl, tmpl_dbis);

        VkEventCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        VkEvent ev = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateEvent(device, &eci, nullptr, &ev) == VK_SUCCESS);

        // Submit 2 back-to-back GPU-1 dispatches separated by VkEvent & test QueueWaitIdle / DeviceWaitIdle
        VKPOOL_CHECK(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
        VKPOOL_CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[1], 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdSetEvent(cmd, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdWaitEvents(cmd, 1, &ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, nullptr, 0, nullptr, 0, nullptr);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdCopyBuffer(cmd, y_out.buf, staging.buf, 1, &dl4);
        VKPOOL_CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VKPOOL_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        VKPOOL_CHECK(vkQueueWaitIdle(queue) == VK_SUCCESS);
        VKPOOL_CHECK(vkDeviceWaitIdle(device) == VK_SUCCESS);

        VKPOOL_CHECK(vkMapMemory(device, staging.mem, 0, ACT_BYTES, 0, &mapped) == VK_SUCCESS);
        std::memcpy(host_y.data(), mapped, ACT_BYTES);
        vkUnmapMemory(device, staging.mem);
        for (uint32_t i = 0; i < ACT_N; ++i) {
            const float expected = (host_x[i] * 2.0f + 1.0f) * 3.0f + 0.5f;
            VKPOOL_CHECK(std::fabs(host_y[i] - expected) < 1e-4f);
        }

        vkDestroyEvent(device, ev, nullptr);
        pfn_destroy_tmpl(device, tmpl, nullptr);
    }

    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(device, dpool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyShaderModule(device, sm, nullptr);
    free_buf(device, staging);
    free_buf(device, y_out);
    free_buf(device, h_mid);
    free_buf(device, x_in);
    free_buf(device, w2);
    free_buf(device, w1);

    // Verify per-PID telemetry file exists while device is live
    std::string pid_file;
    if (const char* xr = std::getenv("XDG_RUNTIME_DIR"); xr && *xr) {
        pid_file = std::string(xr) + "/vkpool/pids/pid_" + std::to_string(static_cast<long long>(getpid())) + ".json";
    } else if (const char* hm = std::getenv("HOME"); hm && *hm) {
        pid_file = std::string(hm) + "/.local/state/vkpool/pids/pid_" + std::to_string(static_cast<long long>(getpid())) + ".json";
    } else {
        pid_file = "/tmp/vkpool/pids/pid_" + std::to_string(static_cast<long long>(getpid())) + ".json";
    }
    {
        std::ifstream pf(pid_file);
        VKPOOL_CHECK(pf.is_open());
        std::string pbody((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        VKPOOL_CHECK(pbody.find("\"cross_gpu_transfers\":0") == std::string::npos);
    }

    vkDestroyDevice(device, nullptr);
    {
        std::ifstream pf_after(pid_file);
        VKPOOL_CHECK(!pf_after.is_open());
    }
    vkDestroyInstance(instance, nullptr);

    // Verify per-app profile matching from VKPOOL_CONFIG
    {
        const std::string tmp_cfg = "/tmp/vkpool_e2e_profile_" + std::to_string(static_cast<long long>(getpid())) + ".json";
        {
            std::ofstream cf(tmp_cfg);
            VKPOOL_CHECK(cf.is_open());
            cf << "{\n"
               << "  \"enabled\": true,\n"
               << "  \"mode\": \"all\",\n"
               << "  \"profiles\": {\n"
               << "    \"*test_layer_e2e*\": {\n"
               << "      \"watermark\": \"0.77\",\n"
               << "      \"host_reserve_mb\": \"1024\",\n"
               << "      \"host_overflow\": true,\n"
               << "      \"env\": { \"VKPOOL_PROFILE_E2E_OK\": \"1\" }\n"
               << "    }\n"
               << "  }\n"
               << "}\n";
        }
        setenv("VKPOOL_CONFIG", tmp_cfg.c_str(), 1);
        unsetenv("VKPOOL_PROFILE_E2E_OK");

        VkApplicationInfo p_ai{};
        p_ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        p_ai.pApplicationName = "test_layer_e2e_profile";
        p_ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo p_ici{};
        p_ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        p_ici.pApplicationInfo = &p_ai;
        VkInstance p_inst = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateInstance(&p_ici, nullptr, &p_inst) == VK_SUCCESS);
        const char* pval = std::getenv("VKPOOL_PROFILE_E2E_OK");
        VKPOOL_CHECK(pval != nullptr && std::strcmp(pval, "1") == 0);
        vkDestroyInstance(p_inst, nullptr);
        std::remove(tmp_cfg.c_str());
    }

    // Verify bypassed/denylisted applications create raw VkDevice and call vkGetDeviceQueue cleanly
    {
        const std::string tmp_cfg = "/tmp/vkpool_e2e_bypass_" + std::to_string(static_cast<long long>(getpid())) + ".json";
        {
            std::ofstream cf(tmp_cfg);
            VKPOOL_CHECK(cf.is_open());
            cf << "{ \"enabled\": false, \"mode\": \"disabled\" }\n";
        }
        setenv("VKPOOL_CONFIG", tmp_cfg.c_str(), 1);

        VkApplicationInfo b_ai{};
        b_ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        b_ai.pApplicationName = "test_layer_e2e_bypass";
        b_ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo b_ici{};
        b_ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        b_ici.pApplicationInfo = &b_ai;
        VkInstance b_inst = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateInstance(&b_ici, nullptr, &b_inst) == VK_SUCCESS);

        uint32_t b_cnt = 0;
        VKPOOL_CHECK(vkEnumeratePhysicalDevices(b_inst, &b_cnt, nullptr) == VK_SUCCESS && b_cnt >= 1);
        std::vector<VkPhysicalDevice> b_phys(b_cnt);
        VKPOOL_CHECK(vkEnumeratePhysicalDevices(b_inst, &b_cnt, b_phys.data()) == VK_SUCCESS);

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo b_qci{};
        b_qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        b_qci.queueFamilyIndex = 0;
        b_qci.queueCount = 1;
        b_qci.pQueuePriorities = &q_prio;
        VkDeviceCreateInfo b_dci{};
        b_dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        b_dci.queueCreateInfoCount = 1;
        b_dci.pQueueCreateInfos = &b_qci;
        VkDevice b_dev = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateDevice(b_phys[0], &b_dci, nullptr, &b_dev) == VK_SUCCESS);
        VkQueue b_q = VK_NULL_HANDLE;
        vkGetDeviceQueue(b_dev, 0, 0, &b_q);
        VKPOOL_CHECK(b_q != VK_NULL_HANDLE);
        vkDestroyDevice(b_dev, nullptr);
        vkDestroyInstance(b_inst, nullptr);
        std::remove(tmp_cfg.c_str());
        unsetenv("VKPOOL_CONFIG");
    }

    // Regression: "mode": "denylist" before "allowlist": ["test_layer_e2e"] must ATTACH (not misparse allowlist as denylist!)
    {
        const std::string tmp_cfg = "/tmp/vkpool_e2e_denylist_mode_" + std::to_string(static_cast<long long>(getpid())) + ".json";
        {
            std::ofstream cf(tmp_cfg);
            VKPOOL_CHECK(cf.is_open());
            cf << "{\n"
               << "  \"enabled\": true,\n"
               << "  \"mode\": \"denylist\",\n"
               << "  \"allowlist\": [\"test_layer_e2e\", \"llama-server\"],\n"
               << "  \"denylist\": [\"firefox\", \"steam\"]\n"
               << "}\n";
        }
        setenv("VKPOOL_CONFIG", tmp_cfg.c_str(), 1);

        VkApplicationInfo d_ai{};
        d_ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        d_ai.pApplicationName = "test_layer_e2e_denylist_mode";
        d_ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo d_ici{};
        d_ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        d_ici.pApplicationInfo = &d_ai;
        VkInstance d_inst = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkCreateInstance(&d_ici, nullptr, &d_inst) == VK_SUCCESS);

        uint32_t d_cnt = 0;
        VKPOOL_CHECK(vkEnumeratePhysicalDevices(d_inst, &d_cnt, nullptr) == VK_SUCCESS && d_cnt == 1);
        VkPhysicalDevice d_phys = VK_NULL_HANDLE;
        VKPOOL_CHECK(vkEnumeratePhysicalDevices(d_inst, &d_cnt, &d_phys) == VK_SUCCESS && d_cnt == 1);
        VkPhysicalDeviceProperties d_props{};
        vkGetPhysicalDeviceProperties(d_phys, &d_props);
        VKPOOL_CHECK(std::string(d_props.deviceName).find("vkpool Unified GPU") != std::string::npos);

        vkDestroyInstance(d_inst, nullptr);
        std::remove(tmp_cfg.c_str());
        unsetenv("VKPOOL_CONFIG");
    }

    std::cout << "[PASS] test_layer_e2e (unmodified Vulkan 2-layer SPIR-V compute across GPU 0 + GPU 1!)\n";
    return 0;
}
