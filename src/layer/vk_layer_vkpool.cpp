#include "vkpool/device_manager.hpp"
#include "vkpool/dispatch_router.hpp"
#include "vkpool/memory_allocator.hpp"
#include "vkpool/transfer_engine.hpp"
#include "vkpool/vkpool.h"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VKPOOL_LAYER_EXPORT __attribute__((visibility("default")))
#else
#define VKPOOL_LAYER_EXPORT
#endif

namespace {

inline void* dispatch_key(void* handle) {
    return *reinterpret_cast<void**>(handle);
}

uint32_t read_env_u32(const char* name, uint32_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    unsigned long parsed = std::strtoul(v, &end, 10);
    return (end == v) ? fallback : static_cast<uint32_t>(parsed);
}

uint64_t read_env_u64(const char* name, uint64_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 10);
    return (end == v) ? fallback : static_cast<uint64_t>(parsed);
}

float read_env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    float parsed = std::strtof(v, &end);
    return (end == v) ? fallback : parsed;
}

uint64_t compute_device_local_vram(const VkPhysicalDeviceMemoryProperties& mem_props) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total += mem_props.memoryHeaps[i].size;
        }
    }
    if (total == 0) {
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            total = std::max<uint64_t>(total, mem_props.memoryHeaps[i].size);
        }
    }
    return total;
}

struct InstanceDispatch {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroupsKHR EnumeratePhysicalDeviceGroupsKHR = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
};

struct MemberPhysicalDevice {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint64_t vram_bytes = 0;
    bool is_simulated = false;
};

struct InstanceState {
    VkInstance instance = VK_NULL_HANDLE;
    InstanceDispatch next{};
    bool enumerated = false;
    bool bypass = false;
    std::vector<MemberPhysicalDevice> members;
    VkPhysicalDevice virtual_phys = VK_NULL_HANDLE;
};

struct DeviceDispatch {
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkBindBufferMemory2 BindBufferMemory2 = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkGetBufferMemoryRequirements2 GetBufferMemoryRequirements2 = nullptr;

    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool ResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCmdPushDescriptorSetKHR CmdPushDescriptorSetKHR = nullptr;
    PFN_vkCreateDescriptorUpdateTemplate CreateDescriptorUpdateTemplate = nullptr;
    PFN_vkDestroyDescriptorUpdateTemplate DestroyDescriptorUpdateTemplate = nullptr;
    PFN_vkUpdateDescriptorSetWithTemplate UpdateDescriptorSetWithTemplate = nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplateKHR CmdPushDescriptorSetWithTemplateKHR = nullptr;

    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkResetCommandPool ResetCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdDispatchIndirect CmdDispatchIndirect = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyBuffer2 CmdCopyBuffer2 = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdPipelineBarrier2 CmdPipelineBarrier2 = nullptr;
    PFN_vkCmdSetEvent CmdSetEvent = nullptr;
    PFN_vkCmdResetEvent CmdResetEvent = nullptr;
    PFN_vkCmdWaitEvents CmdWaitEvents = nullptr;
    PFN_vkCmdWaitEvents2 CmdWaitEvents2 = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkWaitSemaphores WaitSemaphores = nullptr;
    PFN_vkSignalSemaphore SignalSemaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
};

struct SemaphoreRecord {
    bool is_timeline = false;
    uint64_t host_value = 0;
    std::mutex mu;
    std::condition_variable cv;
};

struct PooledMemoryRecord {
    uint32_t owner_device = 0; // 0 = primary, 1..N-1 = secondary
    VkDeviceMemory real_memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint32_t memory_type_index = 0;
    bool is_device_local = false;
    bool is_host_visible = false;
    bool is_host_overflow = false;
    int32_t planner_device = -2; // -2 = none, -1 = host overflow, >=0 = GPU index
};

struct ShadowCopy {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool slab_owned = false;
};

struct PooledBufferRecord {
    VkBufferCreateInfo create_info{};
    uint32_t owner_device = 0;
    /** Opt 1: Lazy write-back residency — which GPU currently holds the freshest data. */
    uint32_t latest_valid_device = 0;
    VkBuffer real_buffer = VK_NULL_HANDLE; // handle on owner_device
    VkDeviceMemory bound_memory = VK_NULL_HANDLE;
    VkDeviceSize bound_offset = 0;
    bool bound = false;
    bool is_host_visible = false;
    bool is_host_overflow = false;
    bool uses_bda = false;
    uint64_t access_count = 0;
    /** Opt 1: Persistent shadow buffers cached per peer GPU index (1..N-1). */
    std::unordered_map<uint32_t, ShadowCopy> shadows;
};

struct ShaderModuleRecord {
    std::vector<uint32_t> spirv;
};

struct DescriptorSetLayoutRecord {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
};

struct PipelineLayoutRecord {
    std::vector<VkDescriptorSetLayout> set_layouts;
    std::vector<VkPushConstantRange> push_ranges;
};

struct ComputePipelineRecord {
    VkShaderModule shader_module = VK_NULL_HANDLE;
    std::string entry_point;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineShaderStageCreateFlags stage_flags = 0;
    bool has_req_subgroup_size = false;
    uint32_t required_subgroup_size = 0;
    std::vector<VkSpecializationMapEntry> spec_entries;
    std::vector<uint8_t> spec_data;
};

/** Opt 2: Cached mirrored pipeline on a secondary GPU (zero recompilation on hot path). */
struct MirroredPipeline {
    uint32_t exec_dev = 0;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    bool uses_push_descriptor = false;
};

struct DescriptorBindingInfo {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
};

struct DescriptorUpdateTemplateRecord {
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
};

struct DescriptorSetRecord {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::unordered_map<uint32_t, DescriptorBindingInfo> bindings;
    bool has_image_binding = false;
};

struct RecordedOp {
    enum class Kind {
        CopyBuffer,
        Dispatch,
        FillBuffer,
        UpdateBuffer,
        DispatchIndirect,
        PipelineBarrier,
        CopyBufferToImage,
        CopyImageToBuffer
    } kind = Kind::CopyBuffer;

    VkBuffer src_buffer = VK_NULL_HANDLE;
    VkBuffer dst_buffer = VK_NULL_HANDLE;
    std::vector<VkBufferCopy> regions;

    // CopyBufferToImage / CopyImageToBuffer
    VkImage image = VK_NULL_HANDLE;
    VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::vector<VkBufferImageCopy> img_regions;

    // FillBuffer / UpdateBuffer
    VkDeviceSize fill_offset = 0;
    VkDeviceSize fill_size = 0;
    uint32_t fill_data = 0;
    std::vector<uint8_t> update_bytes;

    // Dispatch / DispatchIndirect
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> bound_sets;
    std::unordered_map<uint32_t, DescriptorBindingInfo> pushed_bindings;
    std::vector<uint8_t> push_constants;
    uint32_t group_x = 1;
    uint32_t group_y = 1;
    uint32_t group_z = 1;
    VkBuffer indirect_buffer = VK_NULL_HANDLE;
    VkDeviceSize indirect_offset = 0;
};

struct CommandBufferState {
    bool has_cross_gpu_ops = false;
    VkPipeline bound_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout bound_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> bound_sets;
    std::unordered_map<uint32_t, DescriptorBindingInfo> pushed_bindings;
    std::vector<uint8_t> push_constants;
    std::vector<RecordedOp> ops;
};

struct LayerExecSlot {
    static constexpr uint32_t kRingSize = 2;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    uint32_t dpool_max_sets = 0;
    uint32_t dpool_max_descs = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkDescriptorPool ring_dpools[kRingSize]{};
    uint32_t ring_dpool_max_sets[kRingSize]{};
    uint32_t ring_dpool_max_descs[kRingSize]{};
    VkCommandBuffer ring_cmds[kRingSize]{};
    VkFence ring_fences[kRingSize]{};
    bool ring_pending[kRingSize]{};
    uint32_t ring_cursor = 0;
    std::mutex mu;
};

struct DeviceState {
    VkDevice primary_device = VK_NULL_HANDLE;
    InstanceState* instance_state = nullptr;
    bool bypass = false;
    DeviceDispatch next{};
    VkPhysicalDeviceMemoryProperties primary_mem_props{};
    uint32_t primary_compute_qf = 0;
    VkCommandPool primary_helper_pool = VK_NULL_HANDLE;
    LayerExecSlot primary_exec_slot;

    /** Opt 4: Double-buffered persistently mapped pinned staging buffers on GPU 0. */
    static constexpr uint32_t kPrimaryStageSlots = 2;
    VkBuffer primary_stage_buf[kPrimaryStageSlots]{};
    VkDeviceMemory primary_stage_mem[kPrimaryStageSlots]{};
    void* primary_stage_mapped[kPrimaryStageSlots]{};
    VkCommandBuffer primary_stage_cmd[kPrimaryStageSlots]{};
    VkFence primary_stage_fence[kPrimaryStageSlots]{};
    size_t primary_stage_size = 0;

    uint32_t member_count = 1;
    bool primary_has_memory_priority = false;
    std::atomic<bool> has_secondary_allocs{false};
    std::atomic<uint64_t> total_dispatches{0};
    std::atomic<uint64_t> cross_gpu_transfers{0};
    std::atomic<int64_t> last_telemetry_ms{0};
    std::string pid_telemetry_path;

    std::unique_ptr<vkpool::DeviceManager> secondary_mgr;
    std::unique_ptr<vkpool::TransferEngine> secondary_transfer;
    std::vector<std::unique_ptr<LayerExecSlot>> secondary_exec_slots;
    bool secondary_init_attempted = false;
    std::unique_ptr<vkpool::PlacementPlanner> planner;

    std::shared_mutex mu;
    std::mutex cmd_mu; // Dedicated mutex for command-buffer recording state
    std::unordered_map<uint64_t, std::unique_ptr<PooledMemoryRecord>> memories;
    std::unordered_map<uint64_t, PooledBufferRecord> buffers;
    std::unordered_map<uint64_t, ShaderModuleRecord> shaders;
    std::unordered_map<uint64_t, DescriptorSetLayoutRecord> ds_layouts;
    std::unordered_map<uint64_t, PipelineLayoutRecord> pipe_layouts;
    std::unordered_map<uint64_t, ComputePipelineRecord> pipelines;
    std::unordered_map<uint64_t, DescriptorSetRecord> desc_sets;
    std::unordered_map<uint64_t, DescriptorUpdateTemplateRecord> desc_templates;
    std::unordered_map<uint64_t, std::unique_ptr<SemaphoreRecord>> semaphores;
    std::unordered_map<VkCommandBuffer, CommandBufferState> cmd_buffers;
    std::unordered_map<uint64_t, std::vector<VkCommandBuffer>> cmd_pool_cbs;

    struct ShadowSlab {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint32_t mem_type = 0;
        VkDeviceSize size = 0;
        VkDeviceSize used = 0;
    };
    std::unordered_map<uint32_t, std::vector<ShadowSlab>> shadow_slabs;

    /** Opt 2: Cache of mirrored pipelines keyed by (pipeline_handle ^ (exec_dev << 56)). */
    std::unordered_map<uint64_t, MirroredPipeline> mirrored_pipelines;
};

struct DeferredShutdownQueue {
    struct Entry {
        std::unique_ptr<vkpool::TransferEngine> transfer;
        std::unique_ptr<vkpool::DeviceManager> mgr;
    };
    std::mutex mu;
    std::vector<Entry> pending;

    void enqueue(std::unique_ptr<vkpool::TransferEngine> transfer, std::unique_ptr<vkpool::DeviceManager> mgr) {
        if (!mgr && !transfer) return;
        std::lock_guard<std::mutex> lock(mu);
        pending.push_back(Entry{ std::move(transfer), std::move(mgr) });
    }

    void drain() {
        std::vector<Entry> to_close;
        {
            std::lock_guard<std::mutex> lock(mu);
            to_close.swap(pending);
        }
        for (auto& e : to_close) {
            if (e.transfer) e.transfer->shutdown();
            if (e.mgr) e.mgr->shutdown();
        }
    }

    ~DeferredShutdownQueue() {
        for (auto& e : pending) {
            (void)e.transfer.release();
            (void)e.mgr.release();
        }
        pending.clear();
    }
};

std::mutex g_global_mutex;
std::unordered_map<void*, std::unique_ptr<InstanceState>> g_instances;
std::unordered_map<void*, std::unique_ptr<DeviceState>> g_devices;
std::atomic<uint64_t> g_instance_epoch{1};
std::atomic<uint64_t> g_device_epoch{1};
DeferredShutdownQueue g_deferred_shutdown;

InstanceState* get_instance_state(void* dispatchable_handle) {
    void* key = dispatch_key(dispatchable_handle);
    thread_local void* tls_key = nullptr;
    thread_local InstanceState* tls_state = nullptr;
    thread_local uint64_t tls_epoch = 0;
    const uint64_t cur_epoch = g_instance_epoch.load(std::memory_order_acquire);
    if (tls_epoch == cur_epoch && tls_key == key && tls_state != nullptr) {
        return tls_state;
    }
    std::lock_guard<std::mutex> lock(g_global_mutex);
    auto it = g_instances.find(key);
    InstanceState* res = (it == g_instances.end()) ? nullptr : it->second.get();
    if (res) {
        tls_key = key;
        tls_state = res;
        tls_epoch = g_instance_epoch.load(std::memory_order_relaxed);
    }
    return res;
}

DeviceState* get_device_state(void* dispatchable_device_handle) {
    void* key = dispatch_key(dispatchable_device_handle);
    thread_local void* tls_key = nullptr;
    thread_local DeviceState* tls_state = nullptr;
    thread_local uint64_t tls_epoch = 0;
    const uint64_t cur_epoch = g_device_epoch.load(std::memory_order_acquire);
    if (tls_epoch == cur_epoch && tls_key == key && tls_state != nullptr) {
        return tls_state;
    }
    std::lock_guard<std::mutex> lock(g_global_mutex);
    auto it = g_devices.find(key);
    DeviceState* res = (it == g_devices.end()) ? nullptr : it->second.get();
    if (res) {
        tls_key = key;
        tls_state = res;
        tls_epoch = g_device_epoch.load(std::memory_order_relaxed);
    }
    return res;
}

void ensure_enumerated(InstanceState* inst) {
    if (!inst || inst->enumerated) return;

    uint32_t count = 0;
    if (inst->next.EnumeratePhysicalDevices(inst->instance, &count, nullptr) != VK_SUCCESS || count == 0) {
        return;
    }
    std::vector<VkPhysicalDevice> phys(count);
    if (inst->next.EnumeratePhysicalDevices(inst->instance, &count, phys.data()) != VK_SUCCESS) {
        return;
    }

    const bool include_all = (std::getenv("VKPOOL_INCLUDE_ALL_DEVICES") != nullptr);
    std::vector<VkPhysicalDevice> selected;
    for (VkPhysicalDevice pd : phys) {
        VkPhysicalDeviceProperties props{};
        inst->next.GetPhysicalDeviceProperties(pd, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || include_all) {
            selected.push_back(pd);
        }
    }
    if (selected.empty()) selected = phys;

    const uint32_t sim_count = read_env_u32("VKPOOL_SIMULATE_MULTI_GPU", 0);
    bool is_sim = false;
    if (selected.size() == 1 && sim_count > 1) {
        VkPhysicalDevice base = selected[0];
        selected.assign(sim_count, base);
        is_sim = true;
    }

    const uint64_t override_vram_mb = read_env_u64("VKPOOL_VRAM_BUDGET_MB", 0);

    inst->members.clear();
    for (VkPhysicalDevice pd : selected) {
        MemberPhysicalDevice m{};
        m.handle = pd;
        m.is_simulated = is_sim;
        inst->next.GetPhysicalDeviceProperties(pd, &m.props);
        inst->next.GetPhysicalDeviceMemoryProperties(pd, &m.mem_props);
        uint64_t raw = compute_device_local_vram(m.mem_props);
        m.vram_bytes = (override_vram_mb > 0) ? (override_vram_mb * 1024ULL * 1024ULL) : raw;
        inst->members.push_back(m);
    }

    inst->virtual_phys = inst->members.empty() ? VK_NULL_HANDLE : inst->members[0].handle;
    inst->enumerated = true;
}

uint64_t sum_member_vram(const InstanceState* inst) {
    uint64_t total = 0;
    for (const auto& m : inst->members) total += m.vram_bytes;
    return total;
}

void patch_physical_device_properties(const InstanceState* inst, VkPhysicalDeviceProperties* props) {
    if (!inst || !props || inst->members.size() <= 1) return;
    char unified_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    std::snprintf(
        unified_name,
        sizeof(unified_name),
        "vkpool Unified GPU (%ux %.200s)",
        static_cast<unsigned>(inst->members.size()),
        inst->members[0].props.deviceName
    );
    std::strncpy(props->deviceName, unified_name, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
    props->deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1] = '\0';

    for (const auto& m : inst->members) {
        if (m.props.limits.maxStorageBufferRange > 0) {
            props->limits.maxStorageBufferRange = std::min(
                props->limits.maxStorageBufferRange,
                m.props.limits.maxStorageBufferRange
            );
        }
    }
}

bool query_safe_host_ram_bytes(uint64_t* out_safe_avail) {
    if (!out_safe_avail) return false;
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    FILE* mf = std::fopen("/proc/meminfo", "r");
    if (!mf) return false;
    char line[256]{};
    while (std::fgets(line, sizeof(line), mf)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &val) == 1) {
            mem_total_kb = static_cast<uint64_t>(val);
        } else if (std::sscanf(line, "MemAvailable: %llu kB", &val) == 1) {
            mem_avail_kb = static_cast<uint64_t>(val);
        }
        if (mem_total_kb && mem_avail_kb) break;
    }
    std::fclose(mf);
    if (mem_avail_kb == 0) return false;

    const uint64_t mem_total = mem_total_kb * 1024ULL;
    const uint64_t mem_avail = mem_avail_kb * 1024ULL;
    uint64_t reserve = std::max<uint64_t>(512ULL * 1024ULL * 1024ULL, mem_total / 10);
    if (const char* env_res = std::getenv("VKPOOL_HOST_RESERVE_MB"); env_res && *env_res) {
        reserve = static_cast<uint64_t>(std::strtoull(env_res, nullptr, 10)) * 1024ULL * 1024ULL;
    }
    *out_safe_avail = (mem_avail > reserve) ? (mem_avail - reserve) : 0;
    return true;
}

uint32_t find_primary_vram_heap_index(const VkPhysicalDeviceMemoryProperties& mem_props, uint64_t* out_other_dl_bytes) {
    uint32_t best_idx = UINT32_MAX;
    uint64_t best_size = 0;
    uint64_t total_dl = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total_dl += mem_props.memoryHeaps[i].size;
            if (best_idx == UINT32_MAX || mem_props.memoryHeaps[i].size > best_size) {
                best_idx = i;
                best_size = mem_props.memoryHeaps[i].size;
            }
        }
    }
    if (out_other_dl_bytes) {
        *out_other_dl_bytes = (best_idx != UINT32_MAX && total_dl > best_size) ? (total_dl - best_size) : 0;
    }
    if (best_idx == UINT32_MAX && mem_props.memoryHeapCount > 0) {
        best_idx = 0;
    }
    return best_idx;
}

void patch_memory_properties(const InstanceState* inst, VkPhysicalDeviceMemoryProperties* mem_props) {
    if (!inst || !mem_props || inst->members.size() <= 1) return;
    const uint64_t combined_vram = sum_member_vram(inst);
    uint64_t other_dl = 0;
    const uint32_t target_heap = find_primary_vram_heap_index(*mem_props, &other_dl);
    if (target_heap != UINT32_MAX) {
        // Preserve smaller DEVICE_LOCAL heaps (e.g. 256 MiB non-ReBAR BAR on Mesa RADV)
        // and place the pooled VRAM capacity into the primary DEVICE_LOCAL heap.
        mem_props->memoryHeaps[target_heap].size =
            (combined_vram > other_dl) ? (combined_vram - other_dl) : combined_vram;
    }
}

thread_local bool g_in_internal_init = false;

bool ensure_secondary_mgr(DeviceState* dstate) {
    if (!dstate || dstate->member_count <= 1) return false;
    std::unique_lock<std::shared_mutex> lock(dstate->mu);
    if (dstate->secondary_mgr) return true;
    if (dstate->secondary_init_attempted) return false;
    dstate->secondary_init_attempted = true;

    struct InternalInitScope {
        InternalInitScope() { g_in_internal_init = true; }
        ~InternalInitScope() { g_in_internal_init = false; }
    } init_scope;

    auto mgr = std::make_unique<vkpool::DeviceManager>();
    const uint32_t sim_count = read_env_u32("VKPOOL_SIMULATE_MULTI_GPU", 0);
    const bool enable_p2p = read_env_u32("VKPOOL_DMABUF_P2P", 1) != 0;
    if (mgr->initialize(VK_NULL_HANDLE, sim_count, enable_p2p, nullptr) == VK_SUCCESS &&
        mgr->device_count() > 1) {
        auto xfer = std::make_unique<vkpool::TransferEngine>();
        const size_t chunk = static_cast<size_t>(read_env_u32("VKPOOL_STAGING_MB", 32)) * 1024ULL * 1024ULL;
        const uint32_t depth = read_env_u32("VKPOOL_RING_DEPTH", 4);
        if (xfer->initialize(mgr.get(), chunk, depth, enable_p2p) == VK_SUCCESS) {
            dstate->secondary_exec_slots.resize(mgr->device_count());
            for (uint32_t i = 0; i < mgr->device_count(); ++i) {
                dstate->secondary_exec_slots[i] = std::make_unique<LayerExecSlot>();
            }
            dstate->secondary_mgr = std::move(mgr);
            dstate->secondary_transfer = std::move(xfer);
        } else {
            mgr->shutdown();
        }
    }

    return dstate->secondary_mgr != nullptr;
}

// ---------------------------------------------------------------------------
// Opt 4: Pre-Allocated Persistently Mapped Pinned Staging Buffer on GPU 0
// ---------------------------------------------------------------------------

VkResult ensure_primary_helper_pool(DeviceState* dstate) {
    if (dstate->primary_helper_pool != VK_NULL_HANDLE) return VK_SUCCESS;
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = dstate->primary_compute_qf;
    return dstate->next.CreateCommandPool(dstate->primary_device, &cpci, nullptr, &dstate->primary_helper_pool);
}

VkResult ensure_primary_staging(DeviceState* dstate) {
    if (dstate->primary_stage_buf[0] != VK_NULL_HANDLE) return VK_SUCCESS;

    VkResult pool_res = ensure_primary_helper_pool(dstate);
    if (pool_res != VK_SUCCESS) return pool_res;

    const size_t stage_bytes = std::clamp<size_t>(
        static_cast<size_t>(read_env_u32("VKPOOL_STAGING_MB", 16)) * 1024ULL * 1024ULL,
        1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL
    );

    auto cleanup_all = [&]() {
        for (uint32_t s = 0; s < DeviceState::kPrimaryStageSlots; ++s) {
            if (dstate->primary_stage_fence[s] != VK_NULL_HANDLE && dstate->next.DestroyFence) {
                dstate->next.DestroyFence(dstate->primary_device, dstate->primary_stage_fence[s], nullptr);
                dstate->primary_stage_fence[s] = VK_NULL_HANDLE;
            }
            if (dstate->primary_stage_cmd[s] != VK_NULL_HANDLE && dstate->next.FreeCommandBuffers) {
                dstate->next.FreeCommandBuffers(dstate->primary_device, dstate->primary_helper_pool, 1, &dstate->primary_stage_cmd[s]);
                dstate->primary_stage_cmd[s] = VK_NULL_HANDLE;
            }
            if (dstate->primary_stage_mapped[s] && dstate->primary_stage_mem[s] != VK_NULL_HANDLE) {
                dstate->next.UnmapMemory(dstate->primary_device, dstate->primary_stage_mem[s]);
                dstate->primary_stage_mapped[s] = nullptr;
            }
            if (dstate->primary_stage_buf[s] != VK_NULL_HANDLE) {
                dstate->next.DestroyBuffer(dstate->primary_device, dstate->primary_stage_buf[s], nullptr);
                dstate->primary_stage_buf[s] = VK_NULL_HANDLE;
            }
            if (dstate->primary_stage_mem[s] != VK_NULL_HANDLE) {
                dstate->next.FreeMemory(dstate->primary_device, dstate->primary_stage_mem[s], nullptr);
                dstate->primary_stage_mem[s] = VK_NULL_HANDLE;
            }
        }
    };

    for (uint32_t s = 0; s < DeviceState::kPrimaryStageSlots; ++s) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = stage_bytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult res = dstate->next.CreateBuffer(dstate->primary_device, &bci, nullptr, &dstate->primary_stage_buf[s]);
        if (res != VK_SUCCESS) { cleanup_all(); return res; }

        VkMemoryRequirements req{};
        dstate->next.GetBufferMemoryRequirements(dstate->primary_device, dstate->primary_stage_buf[s], &req);
        uint32_t mtype = vkpool::DeviceManager::find_memory_type(
            dstate->primary_mem_props,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        );
        if (mtype == UINT32_MAX) {
            mtype = vkpool::DeviceManager::find_memory_type(
                dstate->primary_mem_props,
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0
            );
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;
        res = dstate->next.AllocateMemory(dstate->primary_device, &mai, nullptr, &dstate->primary_stage_mem[s]);
        if (res == VK_SUCCESS) {
            res = dstate->next.BindBufferMemory(dstate->primary_device, dstate->primary_stage_buf[s], dstate->primary_stage_mem[s], 0);
        }
        if (res == VK_SUCCESS) {
            res = dstate->next.MapMemory(
                dstate->primary_device, dstate->primary_stage_mem[s], 0, stage_bytes, 0, &dstate->primary_stage_mapped[s]
            );
        }
        if (res == VK_SUCCESS) {
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = dstate->primary_helper_pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            res = dstate->next.AllocateCommandBuffers(dstate->primary_device, &cbai, &dstate->primary_stage_cmd[s]);
        }
        if (res == VK_SUCCESS) {
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            res = dstate->next.CreateFence(dstate->primary_device, &fci, nullptr, &dstate->primary_stage_fence[s]);
        }
        if (res != VK_SUCCESS) { cleanup_all(); return res; }
    }
    dstate->primary_stage_size = stage_bytes;
    return VK_SUCCESS;
}

VkResult primary_submit_one_shot(
    DeviceState* dstate,
    VkQueue queue,
    const std::function<void(VkCommandBuffer)>& record_fn
) {
    VkResult res = ensure_primary_helper_pool(dstate);
    if (res != VK_SUCCESS) return res;

    auto& slot = dstate->primary_exec_slot;
    std::lock_guard<std::mutex> slock(slot.mu);

    if (slot.cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = dstate->primary_helper_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        res = dstate->next.AllocateCommandBuffers(dstate->primary_device, &cbai, &slot.cmd);
        if (res != VK_SUCCESS) return res;
    }
    if (slot.fence == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        res = dstate->next.CreateFence(dstate->primary_device, &fci, nullptr, &slot.fence);
        if (res != VK_SUCCESS) return res;
    } else if (dstate->next.ResetFences) {
        dstate->next.ResetFences(dstate->primary_device, 1, &slot.fence);
    }

    if (dstate->next.ResetCommandBuffer) {
        dstate->next.ResetCommandBuffer(slot.cmd, 0);
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dstate->next.BeginCommandBuffer(slot.cmd, &bi);
    record_fn(slot.cmd);
    dstate->next.EndCommandBuffer(slot.cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &slot.cmd;
    res = dstate->next.QueueSubmit(queue, 1, &si, slot.fence);
    if (res == VK_SUCCESS) {
        res = dstate->next.WaitForFences(dstate->primary_device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
    }
    return res;
}

/** Zero-malloc double-buffered cross-boundary transfer: GPU 0 buffer <-> GPU k buffer. */
VkResult copy_primary_to_secondary(
    DeviceState* dstate,
    VkQueue primary_queue,
    const PooledBufferRecord& src_rec,
    VkDeviceSize src_offset,
    uint32_t dst_dev,
    VkBuffer dst_buf,
    VkDeviceSize dst_offset,
    VkDeviceSize size
) {
    if (size == 0) return VK_SUCCESS;
    dstate->cross_gpu_transfers.fetch_add(1, std::memory_order_relaxed);
    if (src_rec.is_host_visible && src_rec.bound_memory != VK_NULL_HANDLE) {
        void* mapped = nullptr;
        VkResult res = dstate->next.MapMemory(
            dstate->primary_device, src_rec.bound_memory, src_rec.bound_offset + src_offset, size, 0, &mapped
        );
        if (res == VK_SUCCESS) {
            res = dstate->secondary_transfer->upload_to_buffer(
                dst_dev, dst_buf, static_cast<size_t>(dst_offset), mapped, static_cast<size_t>(size)
            );
            dstate->next.UnmapMemory(dstate->primary_device, src_rec.bound_memory);
            return res;
        }
    }

    VkResult res = ensure_primary_staging(dstate);
    if (res != VK_SUCCESS) return res;

    auto launch_primary_read = [&](uint32_t sidx, VkDeviceSize off, VkDeviceSize chunk) -> VkResult {
        VkFence f = dstate->primary_stage_fence[sidx];
        VkCommandBuffer cmd = dstate->primary_stage_cmd[sidx];
        VkResult r = dstate->next.WaitForFences(dstate->primary_device, 1, &f, VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) return r;
        if (dstate->next.ResetFences) dstate->next.ResetFences(dstate->primary_device, 1, &f);
        if (dstate->next.ResetCommandBuffer) dstate->next.ResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dstate->next.BeginCommandBuffer(cmd, &bi);
        VkBufferCopy reg{ src_offset + off, 0, chunk };
        dstate->next.CmdCopyBuffer(cmd, src_rec.real_buffer, dstate->primary_stage_buf[sidx], 1, &reg);
        dstate->next.EndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        return dstate->next.QueueSubmit(primary_queue, 1, &si, f);
    };

    struct Pending { uint32_t sidx; VkDeviceSize off; VkDeviceSize chunk; };
    Pending q[DeviceState::kPrimaryStageSlots]{};
    uint32_t q_head = 0, q_tail = 0, q_count = 0, cursor = 0;
    VkDeviceSize launched = 0, completed = 0;

    while (launched < size && q_count < DeviceState::kPrimaryStageSlots) {
        const VkDeviceSize chunk = std::min<VkDeviceSize>(size - launched, dstate->primary_stage_size);
        res = launch_primary_read(cursor, launched, chunk);
        if (res != VK_SUCCESS) return res;
        q[q_tail] = Pending{ cursor, launched, chunk };
        q_tail = (q_tail + 1) % DeviceState::kPrimaryStageSlots;
        ++q_count;
        cursor = (cursor + 1) % DeviceState::kPrimaryStageSlots;
        launched += chunk;
    }

    while (completed < size) {
        const Pending p = q[q_head];
        q_head = (q_head + 1) % DeviceState::kPrimaryStageSlots;
        --q_count;
        res = dstate->next.WaitForFences(dstate->primary_device, 1, &dstate->primary_stage_fence[p.sidx], VK_TRUE, UINT64_MAX);
        if (res != VK_SUCCESS) return res;

        // Overlap next GPU 0 DMA read while secondary_transfer uploads current chunk
        if (launched < size) {
            const VkDeviceSize chunk = std::min<VkDeviceSize>(size - launched, dstate->primary_stage_size);
            res = launch_primary_read(cursor, launched, chunk);
            if (res != VK_SUCCESS) return res;
            q[q_tail] = Pending{ cursor, launched, chunk };
            q_tail = (q_tail + 1) % DeviceState::kPrimaryStageSlots;
            ++q_count;
            cursor = (cursor + 1) % DeviceState::kPrimaryStageSlots;
            launched += chunk;
        }

        res = dstate->secondary_transfer->upload_to_buffer(
            dst_dev, dst_buf, static_cast<size_t>(dst_offset + p.off),
            dstate->primary_stage_mapped[p.sidx], static_cast<size_t>(p.chunk)
        );
        if (res != VK_SUCCESS) return res;
        completed += p.chunk;
    }
    return VK_SUCCESS;
}

VkResult copy_secondary_to_primary(
    DeviceState* dstate,
    VkQueue primary_queue,
    uint32_t src_dev,
    VkBuffer src_buf,
    VkDeviceSize src_offset,
    const PooledBufferRecord& dst_rec,
    VkDeviceSize dst_offset,
    VkDeviceSize size
) {
    if (size == 0) return VK_SUCCESS;
    if (dst_rec.is_host_visible && dst_rec.bound_memory != VK_NULL_HANDLE) {
        void* mapped = nullptr;
        VkResult res = dstate->next.MapMemory(
            dstate->primary_device, dst_rec.bound_memory, dst_rec.bound_offset + dst_offset, size, 0, &mapped
        );
        if (res == VK_SUCCESS) {
            res = dstate->secondary_transfer->download_from_buffer(
                src_dev, src_buf, static_cast<size_t>(src_offset), mapped, static_cast<size_t>(size)
            );
            dstate->next.UnmapMemory(dstate->primary_device, dst_rec.bound_memory);
            return res;
        }
    }

    VkResult res = ensure_primary_staging(dstate);
    if (res != VK_SUCCESS) return res;

    VkDeviceSize copied = 0;
    uint32_t cursor = 0;
    while (copied < size) {
        const VkDeviceSize chunk = std::min<VkDeviceSize>(size - copied, dstate->primary_stage_size);
        const uint32_t sidx = cursor;
        cursor = (cursor + 1) % DeviceState::kPrimaryStageSlots;

        res = dstate->next.WaitForFences(dstate->primary_device, 1, &dstate->primary_stage_fence[sidx], VK_TRUE, UINT64_MAX);
        if (res != VK_SUCCESS) return res;

        res = dstate->secondary_transfer->download_from_buffer(
            src_dev, src_buf, static_cast<size_t>(src_offset + copied),
            dstate->primary_stage_mapped[sidx], static_cast<size_t>(chunk)
        );
        if (res != VK_SUCCESS) return res;

        if (dstate->next.ResetFences) dstate->next.ResetFences(dstate->primary_device, 1, &dstate->primary_stage_fence[sidx]);
        if (dstate->next.ResetCommandBuffer) dstate->next.ResetCommandBuffer(dstate->primary_stage_cmd[sidx], 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dstate->next.BeginCommandBuffer(dstate->primary_stage_cmd[sidx], &bi);
        VkBufferCopy reg{ 0, dst_offset + copied, chunk };
        dstate->next.CmdCopyBuffer(dstate->primary_stage_cmd[sidx], dstate->primary_stage_buf[sidx], dst_rec.real_buffer, 1, &reg);
        dstate->next.EndCommandBuffer(dstate->primary_stage_cmd[sidx]);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &dstate->primary_stage_cmd[sidx];
        res = dstate->next.QueueSubmit(primary_queue, 1, &si, dstate->primary_stage_fence[sidx]);
        if (res != VK_SUCCESS) return res;
        copied += chunk;
    }
    return dstate->next.WaitForFences(
        dstate->primary_device, DeviceState::kPrimaryStageSlots, dstate->primary_stage_fence, VK_TRUE, UINT64_MAX
    );
}

/** Opt 1: Ensure a persistent shadow buffer exists on `target_dev` (1..N-1) for `rec`. */
VkBuffer get_or_create_shadow_locked(DeviceState* dstate, PooledBufferRecord& rec, uint32_t target_dev) {
    if (rec.owner_device == target_dev) return rec.real_buffer;
    auto it = rec.shadows.find(target_dev);
    if (it != rec.shadows.end()) return it->second.buffer;

    auto& dev = dstate->secondary_mgr->device(target_dev);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<VkDeviceSize>(rec.create_info.size, 16);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    ShadowCopy sh{};
    if (vkCreateBuffer(dev.device, &bci, nullptr, &sh.buffer) != VK_SUCCESS) return VK_NULL_HANDLE;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev.device, sh.buffer, &req);
    uint32_t mtype = vkpool::DeviceManager::find_memory_type(
        dev.memory_properties, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0
    );
    if (mtype == UINT32_MAX) {
        mtype = vkpool::DeviceManager::find_memory_type(
            dev.memory_properties, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0
        );
    }

    constexpr VkDeviceSize kShadowSlabBytes = 64ULL * 1024ULL * 1024ULL;
    const VkDeviceSize align = std::max<VkDeviceSize>(1, req.alignment);
    auto align_up = [](VkDeviceSize v, VkDeviceSize a) -> VkDeviceSize {
        return (v + a - 1) & ~(a - 1);
    };

    if (req.size <= kShadowSlabBytes) {
        auto& slabs = dstate->shadow_slabs[target_dev];
        for (auto& slab : slabs) {
            if (slab.mem_type != mtype) continue;
            const VkDeviceSize off = align_up(slab.used, align);
            if (off + req.size <= slab.size) {
                if (vkBindBufferMemory(dev.device, sh.buffer, slab.memory, off) == VK_SUCCESS) {
                    slab.used = off + req.size;
                    sh.memory = slab.memory;
                    sh.slab_owned = true;
                    rec.shadows[target_dev] = sh;
                    return sh.buffer;
                }
            }
        }
        VkMemoryAllocateInfo slab_mai{};
        slab_mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        slab_mai.allocationSize = kShadowSlabBytes;
        slab_mai.memoryTypeIndex = mtype;
        DeviceState::ShadowSlab new_slab{};
        new_slab.mem_type = mtype;
        new_slab.size = kShadowSlabBytes;
        if (vkAllocateMemory(dev.device, &slab_mai, nullptr, &new_slab.memory) == VK_SUCCESS) {
            if (vkBindBufferMemory(dev.device, sh.buffer, new_slab.memory, 0) == VK_SUCCESS) {
                new_slab.used = req.size;
                slabs.push_back(new_slab);
                sh.memory = new_slab.memory;
                sh.slab_owned = true;
                rec.shadows[target_dev] = sh;
                return sh.buffer;
            }
            vkFreeMemory(dev.device, new_slab.memory, nullptr);
        }
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mtype;
    if (vkAllocateMemory(dev.device, &mai, nullptr, &sh.memory) != VK_SUCCESS ||
        vkBindBufferMemory(dev.device, sh.buffer, sh.memory, 0) != VK_SUCCESS) {
        vkDestroyBuffer(dev.device, sh.buffer, nullptr);
        if (sh.memory != VK_NULL_HANDLE) vkFreeMemory(dev.device, sh.memory, nullptr);
        return VK_NULL_HANDLE;
    }
    sh.slab_owned = false;
    rec.shadows[target_dev] = sh;
    return sh.buffer;
}

VkResult flush_secondary_device_slot(DeviceState* dstate, uint32_t exec_dev);
VkResult flush_all_secondary_slots(DeviceState* dstate);

/** Opt 1: Materialize a buffer's freshest data onto `target_dev` ONLY if latest_valid_device != target_dev. */
VkResult materialize_buffer_on_device(
    DeviceState* dstate,
    VkQueue primary_queue,
    VkBuffer buf_handle,
    uint32_t target_dev,
    VkBuffer* out_real_buf
) {
    PooledBufferRecord snapshot{};
    uint32_t src_dev = 0;
    VkBuffer src_buf = VK_NULL_HANDLE;
    VkBuffer dst_buf = VK_NULL_HANDLE;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(buf_handle));
        if (it == dstate->buffers.end()) return VK_ERROR_UNKNOWN;
        auto& rec = it->second;
        src_dev = rec.latest_valid_device;
        src_buf = (src_dev == 0)
            ? rec.real_buffer
            : get_or_create_shadow_locked(dstate, rec, src_dev);
        dst_buf = (target_dev == 0)
            ? rec.real_buffer
            : get_or_create_shadow_locked(dstate, rec, target_dev);
        snapshot = rec;
    }

    if (dst_buf == VK_NULL_HANDLE) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out_real_buf = dst_buf;
    if (src_dev == target_dev) return VK_SUCCESS; // Already hot on target_dev!

    if (src_dev > 0) flush_secondary_device_slot(dstate, src_dev);
    if (target_dev > 0 && target_dev != src_dev) flush_secondary_device_slot(dstate, target_dev);

    VkResult res = VK_SUCCESS;
    if (src_dev == 0 && target_dev > 0) {
        res = copy_primary_to_secondary(
            dstate, primary_queue, snapshot, 0, target_dev, dst_buf, 0, snapshot.create_info.size
        );
    } else if (src_dev > 0 && target_dev == 0) {
        res = copy_secondary_to_primary(
            dstate, primary_queue, src_dev, src_buf, 0, snapshot, 0, snapshot.create_info.size
        );
    } else {
        res = dstate->secondary_transfer->copy_cross_device(
            src_dev, src_buf, 0, target_dev, dst_buf, 0, static_cast<size_t>(snapshot.create_info.size)
        );
    }

    if (res == VK_SUCCESS) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(buf_handle));
        if (it != dstate->buffers.end()) {
            it->second.latest_valid_device = target_dev;
        }
    }
    return res;
}

/** Opt 2: Get or compile+cache a mirrored compute pipeline on secondary GPU `exec_dev`. */
VkResult get_or_create_mirrored_pipeline(
    DeviceState* dstate,
    VkPipeline orig_pipe,
    uint32_t exec_dev,
    const std::vector<VkDescriptorSetLayoutBinding>& bindings,
    MirroredPipeline* out_mp
) {
    const uint64_t cache_key =
        reinterpret_cast<uint64_t>(orig_pipe) ^ (static_cast<uint64_t>(exec_dev) << 56);
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->mirrored_pipelines.find(cache_key);
        if (it != dstate->mirrored_pipelines.end()) {
            *out_mp = it->second;
            return VK_SUCCESS;
        }
    }

    ComputePipelineRecord pipe_rec{};
    ShaderModuleRecord shader_rec{};
    PipelineLayoutRecord pl_rec{};
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto pit = dstate->pipelines.find(reinterpret_cast<uint64_t>(orig_pipe));
        if (pit == dstate->pipelines.end()) return VK_ERROR_UNKNOWN;
        pipe_rec = pit->second;
        auto sit = dstate->shaders.find(reinterpret_cast<uint64_t>(pipe_rec.shader_module));
        if (sit == dstate->shaders.end()) return VK_ERROR_UNKNOWN;
        shader_rec = sit->second;
        auto plit = dstate->pipe_layouts.find(reinterpret_cast<uint64_t>(pipe_rec.layout));
        if (plit == dstate->pipe_layouts.end()) return VK_ERROR_UNKNOWN;
        pl_rec = plit->second;
    }

    auto& dev = dstate->secondary_mgr->device(exec_dev);
    MirroredPipeline mp{};
    mp.exec_dev = exec_dev;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = shader_rec.spirv.size() * sizeof(uint32_t);
    smci.pCode = shader_rec.spirv.data();
    VkResult res = vkCreateShaderModule(dev.device, &smci, nullptr, &mp.sm);

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    if (dev.supports_push_descriptor && dev.pfn_cmd_push_descriptor_set) {
        dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        mp.uses_push_descriptor = true;
    }
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    if (res == VK_SUCCESS) res = vkCreateDescriptorSetLayout(dev.device, &dslci, nullptr, &mp.dsl);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &mp.dsl;
    plci.pushConstantRangeCount = static_cast<uint32_t>(pl_rec.push_ranges.size());
    plci.pPushConstantRanges = pl_rec.push_ranges.empty() ? nullptr : pl_rec.push_ranges.data();
    if (res == VK_SUCCESS) res = vkCreatePipelineLayout(dev.device, &plci, nullptr, &mp.pl);

    VkSpecializationInfo spec_info{};
    if (!pipe_rec.spec_entries.empty()) {
        spec_info.mapEntryCount = static_cast<uint32_t>(pipe_rec.spec_entries.size());
        spec_info.pMapEntries = pipe_rec.spec_entries.data();
        spec_info.dataSize = pipe_rec.spec_data.size();
        spec_info.pData = pipe_rec.spec_data.empty() ? nullptr : pipe_rec.spec_data.data();
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
    req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = pipe_rec.required_subgroup_size;

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.pNext = pipe_rec.has_req_subgroup_size ? &req_sg : nullptr;
    cpci.stage.flags = pipe_rec.stage_flags;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mp.sm;
    cpci.stage.pName = pipe_rec.entry_point.c_str();
    cpci.stage.pSpecializationInfo = pipe_rec.spec_entries.empty() ? nullptr : &spec_info;
    cpci.layout = mp.pl;
    if (res == VK_SUCCESS) res = vkCreateComputePipelines(dev.device, dev.pipeline_cache, 1, &cpci, nullptr, &mp.pipe);

    if (res != VK_SUCCESS) {
        if (mp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev.device, mp.pipe, nullptr);
        if (mp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev.device, mp.pl, nullptr);
        if (mp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev.device, mp.dsl, nullptr);
        if (mp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev.device, mp.sm, nullptr);
        return res;
    }

    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto [it, inserted] = dstate->mirrored_pipelines.emplace(cache_key, mp);
        if (!inserted) {
            if (mp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev.device, mp.pipe, nullptr);
            if (mp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev.device, mp.pl, nullptr);
            if (mp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev.device, mp.dsl, nullptr);
            if (mp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev.device, mp.sm, nullptr);
            *out_mp = it->second;
            return VK_SUCCESS;
        }
    }
    *out_mp = mp;
    return VK_SUCCESS;
}

VkResult replay_copy_op(DeviceState* dstate, VkQueue primary_queue, const RecordedOp& op) {
    PooledBufferRecord src_rec{}, dst_rec{};
    uint32_t src_dev = 0;
    VkBuffer src_buf = VK_NULL_HANDLE;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto sit = dstate->buffers.find(reinterpret_cast<uint64_t>(op.src_buffer));
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
        if (sit == dstate->buffers.end() || dit == dstate->buffers.end()) return VK_ERROR_UNKNOWN;
        src_dev = sit->second.latest_valid_device;
        src_buf = (src_dev == 0)
            ? sit->second.real_buffer
            : get_or_create_shadow_locked(dstate, sit->second, src_dev);
        src_rec = sit->second;
        dst_rec = dit->second;
        dit->second.latest_valid_device = dst_rec.owner_device;
    }

    const uint32_t dst_dev = dst_rec.owner_device;
    if (src_dev > 0) flush_secondary_device_slot(dstate, src_dev);
    if (dst_dev > 0 && dst_dev != src_dev) flush_secondary_device_slot(dstate, dst_dev);
    if (src_dev == 0 && dst_dev == 0) {
        return primary_submit_one_shot(dstate, primary_queue, [&](VkCommandBuffer cmd) {
            dstate->next.CmdCopyBuffer(
                cmd, src_buf, dst_rec.real_buffer,
                static_cast<uint32_t>(op.regions.size()), op.regions.data()
            );
        });
    }
    if (src_dev > 0 && dst_dev > 0) {
        for (const auto& r : op.regions) {
            VkResult res = dstate->secondary_transfer->copy_cross_device(
                src_dev, src_buf, static_cast<size_t>(r.srcOffset),
                dst_dev, dst_rec.real_buffer, static_cast<size_t>(r.dstOffset),
                static_cast<size_t>(r.size)
            );
            if (res != VK_SUCCESS) return res;
        }
        return VK_SUCCESS;
    }
    if (src_dev == 0 && dst_dev > 0) {
        for (const auto& r : op.regions) {
            VkResult res = copy_primary_to_secondary(
                dstate, primary_queue, src_rec, r.srcOffset, dst_dev, dst_rec.real_buffer, r.dstOffset, r.size
            );
            if (res != VK_SUCCESS) return res;
        }
        return VK_SUCCESS;
    }
    for (const auto& r : op.regions) {
        VkResult res = copy_secondary_to_primary(
            dstate, primary_queue, src_dev, src_buf, r.srcOffset, dst_rec, r.dstOffset, r.size
        );
        if (res != VK_SUCCESS) return res;
    }
    return VK_SUCCESS;
}

struct PreparedDispatch {
    uint32_t target_dev = 0;
    bool is_purely_local_gpu0 = false;
    bool force_gpu0 = false;
    const RecordedOp* op = nullptr;
    struct BoundOp {
        uint32_t binding = 0;
        VkBuffer orig_buf = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize effective_size = 0;
        VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bool is_pinned_weight = false;
    };
    std::vector<BoundOp> bound_ops;
};

PreparedDispatch plan_recorded_dispatch(DeviceState* dstate, const RecordedOp& op) {
    PreparedDispatch pd{};
    pd.op = &op;
    std::vector<vkpool::DispatchOperand> router_ops;
    bool any_bda = false;
    bool all_gpu0_valid = true;

    const bool auto_promote = (dstate->member_count > 1 && read_env_u32("VKPOOL_AUTO_PROMOTE", 1) != 0);
    auto pick_promote_device = [&](VkDeviceSize sz) -> int32_t {
        if (!auto_promote || !dstate->planner || !dstate->instance_state) return 0;
        for (uint32_t k = 1; k < dstate->member_count; ++k) {
            const uint64_t cap = static_cast<uint64_t>(
                static_cast<double>(dstate->instance_state->members[k].vram_bytes) * 0.90
            );
            if (dstate->planner->used_vram(k) + sz <= cap) {
                return static_cast<int32_t>(k);
            }
        }
        return 0;
    };

    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t s = 0; s < op.bound_sets.size(); ++s) {
            auto dsit = dstate->desc_sets.find(reinterpret_cast<uint64_t>(op.bound_sets[s]));
            if (dsit == dstate->desc_sets.end()) continue;
            if (dsit->second.has_image_binding) any_bda = true;
            for (const auto& [binding_idx, binfo] : dsit->second.bindings) {
                auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(binfo.buffer));
                if (bit == dstate->buffers.end()) continue;
                auto& brec = bit->second;
                ++brec.access_count;
                if (brec.uses_bda) any_bda = true;
                if (brec.owner_device > 0 || brec.latest_valid_device > 0) all_gpu0_valid = false;
                const VkDeviceSize eff = (binfo.range == VK_WHOLE_SIZE)
                    ? (brec.create_info.size - binfo.offset)
                    : binfo.range;
                const bool is_weight = (eff >= 4ULL * 1024ULL * 1024ULL);

                PreparedDispatch::BoundOp bo{};
                bo.binding = binding_idx;
                bo.orig_buf = binfo.buffer;
                bo.offset = binfo.offset;
                bo.effective_size = eff;
                bo.type = binfo.type;
                bo.is_pinned_weight = is_weight;
                pd.bound_ops.push_back(bo);

                int32_t home = static_cast<int32_t>(brec.latest_valid_device);
                if (brec.is_host_overflow && !brec.uses_bda && home == 0 && brec.access_count >= 4) {
                    const int32_t promo_dev = pick_promote_device(brec.create_info.size);
                    if (promo_dev > 0) {
                        home = promo_dev;
                        all_gpu0_valid = false;
                    }
                }

                vkpool::DispatchOperand dop{};
                dop.buffer_id = pd.bound_ops.size();
                dop.home_device = home;
                dop.size_bytes = static_cast<size_t>(eff);
                dop.is_pinned_weight = is_weight;
                dop.hint = is_weight ? VKPOOL_HINT_WEIGHT_PINNED : VKPOOL_HINT_ACTIVATION;
                dop.is_written = !is_weight;
                router_ops.push_back(dop);
            }
        }
        for (const auto& [binding_idx, binfo] : op.pushed_bindings) {
            auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(binfo.buffer));
            if (bit == dstate->buffers.end()) continue;
            auto& brec = bit->second;
            ++brec.access_count;
            if (brec.uses_bda) any_bda = true;
            if (brec.owner_device > 0 || brec.latest_valid_device > 0) all_gpu0_valid = false;
            const VkDeviceSize eff = (binfo.range == VK_WHOLE_SIZE)
                ? (brec.create_info.size - binfo.offset)
                : binfo.range;
            const bool is_weight = (eff >= 4ULL * 1024ULL * 1024ULL);

            PreparedDispatch::BoundOp bo{};
            bo.binding = binding_idx;
            bo.orig_buf = binfo.buffer;
            bo.offset = binfo.offset;
            bo.effective_size = eff;
            bo.type = binfo.type;
            bo.is_pinned_weight = is_weight;
            pd.bound_ops.push_back(bo);

            int32_t home = static_cast<int32_t>(brec.latest_valid_device);
            if (brec.is_host_overflow && !brec.uses_bda && home == 0 && brec.access_count >= 4) {
                const int32_t promo_dev = pick_promote_device(brec.create_info.size);
                if (promo_dev > 0) {
                    home = promo_dev;
                    all_gpu0_valid = false;
                }
            }

            vkpool::DispatchOperand dop{};
            dop.buffer_id = pd.bound_ops.size();
            dop.home_device = home;
            dop.size_bytes = static_cast<size_t>(eff);
            dop.is_pinned_weight = is_weight;
            dop.hint = is_weight ? VKPOOL_HINT_WEIGHT_PINNED : VKPOOL_HINT_ACTIVATION;
            dop.is_written = !is_weight;
            router_ops.push_back(dop);
        }
    }

    if (any_bda) {
        pd.force_gpu0 = true;
        pd.target_dev = 0;
        pd.is_purely_local_gpu0 = all_gpu0_valid;
        return pd;
    }

    const auto plan = vkpool::DispatchRouter::plan_dispatch(dstate->member_count, router_ops);
    pd.target_dev = plan.target_device;
    pd.is_purely_local_gpu0 = (plan.target_device == 0 && plan.is_purely_local);
    return pd;
}

VkResult flush_secondary_device_slot(DeviceState* dstate, uint32_t exec_dev) {
    if (!dstate || !dstate->secondary_mgr || exec_dev == 0 ||
        exec_dev >= dstate->secondary_exec_slots.size() || !dstate->secondary_exec_slots[exec_dev]) {
        return VK_SUCCESS;
    }
    auto& dev = dstate->secondary_mgr->device(exec_dev);
    auto& slot = *dstate->secondary_exec_slots[exec_dev];
    std::lock_guard<std::mutex> slock(slot.mu);
    VkResult res = VK_SUCCESS;
    for (uint32_t i = 0; i < LayerExecSlot::kRingSize; ++i) {
        if (slot.ring_pending[i] && slot.ring_fences[i] != VK_NULL_HANDLE) {
            VkResult wr = vkWaitForFences(dev.device, 1, &slot.ring_fences[i], VK_TRUE, UINT64_MAX);
            slot.ring_pending[i] = false;
            if (res == VK_SUCCESS && wr != VK_SUCCESS) res = wr;
        }
    }
    return res;
}

VkResult flush_all_secondary_slots(DeviceState* dstate) {
    if (!dstate || !dstate->secondary_mgr) return VK_SUCCESS;
    VkResult res = VK_SUCCESS;
    for (uint32_t i = 1; i < static_cast<uint32_t>(dstate->secondary_exec_slots.size()); ++i) {
        VkResult r = flush_secondary_device_slot(dstate, i);
        if (res == VK_SUCCESS && r != VK_SUCCESS) res = r;
    }
    return res;
}

/**
 * Opt 3: Execute a batch of consecutive dispatches targeting the same secondary GPU `exec_dev`
 * in ONE single VkCommandBuffer separated by vkCmdPipelineBarrier, with cached pipelines (Opt 2)
 * and lazy write-back residency (Opt 1)!
 */
VkResult execute_secondary_dispatch_batch(
    DeviceState* dstate,
    VkQueue primary_queue,
    uint32_t exec_dev,
    const std::vector<PreparedDispatch>& batch
) {
    if (batch.empty()) return VK_SUCCESS;
    if (!ensure_secondary_mgr(dstate)) return VK_ERROR_INITIALIZATION_FAILED;
    auto& dev = dstate->secondary_mgr->device(exec_dev);

    // 1. Materialize all needed inputs onto `exec_dev` & look up cached mirrored pipelines
    std::vector<MirroredPipeline> pipes(batch.size());
    std::vector<std::vector<VkBuffer>> batch_bufs(batch.size());
    uint32_t total_descriptors = 0;

    for (size_t d = 0; d < batch.size(); ++d) {
        const auto& pd = batch[d];
        batch_bufs[d].resize(pd.bound_ops.size(), VK_NULL_HANDLE);
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.reserve(pd.bound_ops.size());

        for (size_t i = 0; i < pd.bound_ops.size(); ++i) {
            const auto& bo = pd.bound_ops[i];
            VkResult r = materialize_buffer_on_device(
                dstate, primary_queue, bo.orig_buf, exec_dev, &batch_bufs[d][i]
            );
            if (r != VK_SUCCESS) return r;

            VkDescriptorSetLayoutBinding b{};
            b.binding = bo.binding;
            b.descriptorType = bo.type;
            b.descriptorCount = 1;
            b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings.push_back(b);
            ++total_descriptors;
        }

        VkResult r = get_or_create_mirrored_pipeline(dstate, pd.op->pipeline, exec_dev, bindings, &pipes[d]);
        if (r != VK_SUCCESS) return r;
    }

    // 2. Reuse per-device LayerExecSlot async ring
    auto& slot = *dstate->secondary_exec_slots.at(exec_dev);
    std::lock_guard<std::mutex> slock(slot.mu);
    const uint32_t rc = slot.ring_cursor;
    slot.ring_cursor = (rc + 1) % LayerExecSlot::kRingSize;

    bool all_push_desc = true;
    for (const auto& mp : pipes) {
        if (!mp.uses_push_descriptor) { all_push_desc = false; break; }
    }

    if (slot.ring_fences[rc] == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkResult r = vkCreateFence(dev.device, &fci, nullptr, &slot.ring_fences[rc]);
        if (r != VK_SUCCESS) return r;
    } else if (slot.ring_pending[rc]) {
        VkResult wr = vkWaitForFences(dev.device, 1, &slot.ring_fences[rc], VK_TRUE, UINT64_MAX);
        slot.ring_pending[rc] = false;
        if (wr != VK_SUCCESS) return wr;
        vkResetFences(dev.device, 1, &slot.ring_fences[rc]);
    } else {
        vkResetFences(dev.device, 1, &slot.ring_fences[rc]);
    }

    if (slot.ring_cmds[rc] == VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = dev.compute_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkResult r = vkAllocateCommandBuffers(dev.device, &cbai, &slot.ring_cmds[rc]);
        if (r != VK_SUCCESS) return r;
    }

    VkCommandBuffer cmd = slot.ring_cmds[rc];
    VkFence fence = slot.ring_fences[rc];

    std::vector<VkDescriptorSet> dsets(batch.size(), VK_NULL_HANDLE);
    VkResult res = VK_SUCCESS;
    if (!all_push_desc) {
        const uint32_t needed_sets = static_cast<uint32_t>(batch.size());
        const uint32_t needed_descs = std::max<uint32_t>(1u, total_descriptors);
        if (slot.ring_dpools[rc] == VK_NULL_HANDLE ||
            slot.ring_dpool_max_sets[rc] < needed_sets ||
            slot.ring_dpool_max_descs[rc] < needed_descs) {
            if (slot.ring_dpools[rc] != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(dev.device, slot.ring_dpools[rc], nullptr);
                slot.ring_dpools[rc] = VK_NULL_HANDLE;
            }
            const uint32_t alloc_sets = std::max<uint32_t>(needed_sets, 64u);
            const uint32_t alloc_descs = std::max<uint32_t>(needed_descs, 256u);
            VkDescriptorPoolSize dps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, alloc_descs };
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets = alloc_sets;
            dpci.poolSizeCount = 1;
            dpci.pPoolSizes = &dps;
            res = vkCreateDescriptorPool(dev.device, &dpci, nullptr, &slot.ring_dpools[rc]);
            if (res != VK_SUCCESS) return res;
            slot.ring_dpool_max_sets[rc] = alloc_sets;
            slot.ring_dpool_max_descs[rc] = alloc_descs;
        } else {
            res = vkResetDescriptorPool(dev.device, slot.ring_dpools[rc], 0);
            if (res != VK_SUCCESS) return res;
        }

        std::vector<VkDescriptorSetLayout> set_layouts(batch.size());
        for (size_t d = 0; d < batch.size(); ++d) set_layouts[d] = pipes[d].dsl;
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = slot.ring_dpools[rc];
        dsai.descriptorSetCount = static_cast<uint32_t>(batch.size());
        dsai.pSetLayouts = set_layouts.data();
        res = vkAllocateDescriptorSets(dev.device, &dsai, dsets.data());
    }

    if (res == VK_SUCCESS) {
        std::vector<VkDescriptorBufferInfo> dbis;
        std::vector<VkWriteDescriptorSet> writes;
        dbis.reserve(total_descriptors);
        writes.reserve(total_descriptors);
        std::vector<uint32_t> per_dispatch_write_off(batch.size(), 0);
        for (size_t d = 0; d < batch.size(); ++d) {
            per_dispatch_write_off[d] = static_cast<uint32_t>(writes.size());
            for (size_t i = 0; i < batch[d].bound_ops.size(); ++i) {
                const auto& bo = batch[d].bound_ops[i];
                dbis.push_back(VkDescriptorBufferInfo{ batch_bufs[d][i], bo.offset, bo.effective_size });
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = dsets[d];
                w.dstBinding = bo.binding;
                w.descriptorCount = 1;
                w.descriptorType = bo.type;
                w.pBufferInfo = &dbis.back();
                writes.push_back(w);
            }
        }
        if (!all_push_desc && !writes.empty()) {
            vkUpdateDescriptorSets(dev.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }

        // 3. Record ALL dispatches in the batch into ONE reusable VkCommandBuffer with compute barriers
        std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);

        VkPipeline last_pipe = VK_NULL_HANDLE;
        VkPipelineLayout last_pl = VK_NULL_HANDLE;
        std::vector<uint8_t> last_pc;
        for (size_t d = 0; d < batch.size(); ++d) {
            if (d > 0) {
                VkMemoryBarrier mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &mb, 0, nullptr, 0, nullptr
                );
            }
            if (pipes[d].pipe != last_pipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[d].pipe);
                last_pipe = pipes[d].pipe;
            }
            if (all_push_desc) {
                const uint32_t wcount = static_cast<uint32_t>(batch[d].bound_ops.size());
                if (wcount > 0) {
                    dev.pfn_cmd_push_descriptor_set(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[d].pl,
                        0, wcount, writes.data() + per_dispatch_write_off[d]
                    );
                }
            } else {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[d].pl, 0, 1, &dsets[d], 0, nullptr);
            }
            if (!batch[d].op->push_constants.empty() &&
                (pipes[d].pl != last_pl || batch[d].op->push_constants != last_pc)) {
                vkCmdPushConstants(
                    cmd, pipes[d].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                    0, static_cast<uint32_t>(batch[d].op->push_constants.size()),
                    batch[d].op->push_constants.data()
                );
                last_pl = pipes[d].pl;
                last_pc = batch[d].op->push_constants;
            }
            vkCmdDispatch(cmd, batch[d].op->group_x, batch[d].op->group_y, batch[d].op->group_z);
        }
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        res = vkQueueSubmit(dev.compute_queue, 1, &si, fence);
        if (res == VK_SUCCESS) {
            slot.ring_pending[rc] = true;
        }
    }

    // 4. Opt 1 (Lazy Write-Back): mark non-weight operands latest_valid on `exec_dev` (NO copy back to GPU 0!)
    if (res == VK_SUCCESS) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (const auto& pd : batch) {
            for (const auto& bo : pd.bound_ops) {
                if (!bo.is_pinned_weight) {
                    auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(bo.orig_buf));
                    if (it != dstate->buffers.end()) {
                        it->second.latest_valid_device = exec_dev;
                    }
                }
            }
        }
    }
    return res;
}

template <typename RecordFn>
VkResult secondary_submit_one_shot(
    DeviceState* dstate,
    uint32_t exec_dev,
    RecordFn&& record_fn
) {
    if (!ensure_secondary_mgr(dstate)) return VK_ERROR_INITIALIZATION_FAILED;
    auto& dev = dstate->secondary_mgr->device(exec_dev);
    auto& slot = *dstate->secondary_exec_slots.at(exec_dev);
    std::lock_guard<std::mutex> slock(slot.mu);

    if (slot.cmd == VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = dev.compute_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkResult r = vkAllocateCommandBuffers(dev.device, &cbai, &slot.cmd);
        if (r != VK_SUCCESS) return r;
    }
    if (slot.fence == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkResult r = vkCreateFence(dev.device, &fci, nullptr, &slot.fence);
        if (r != VK_SUCCESS) return r;
    } else {
        vkResetFences(dev.device, 1, &slot.fence);
    }

    std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
    vkResetCommandBuffer(slot.cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult r = vkBeginCommandBuffer(slot.cmd, &bi);
    if (r != VK_SUCCESS) return r;

    record_fn(slot.cmd);

    r = vkEndCommandBuffer(slot.cmd);
    if (r != VK_SUCCESS) return r;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &slot.cmd;
    r = vkQueueSubmit(dev.compute_queue, 1, &si, slot.fence);
    if (r == VK_SUCCESS) {
        r = vkWaitForFences(dev.device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
    }
    return r;
}

VkResult replay_fill_op(DeviceState* dstate, VkQueue primary_queue, const RecordedOp& op) {
    uint32_t target_dev = 0;
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
        if (it == dstate->buffers.end()) return VK_ERROR_UNKNOWN;
        target_dev = it->second.owner_device;
    }
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkResult res = materialize_buffer_on_device(dstate, primary_queue, op.dst_buffer, target_dev, &real_buf);
    if (res != VK_SUCCESS) return res;

    if (target_dev == 0) {
        res = primary_submit_one_shot(dstate, primary_queue, [&](VkCommandBuffer cmd) {
            dstate->next.CmdFillBuffer(cmd, real_buf, op.fill_offset, op.fill_size, op.fill_data);
        });
    } else {
        res = secondary_submit_one_shot(dstate, target_dev, [&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, real_buf, op.fill_offset, op.fill_size, op.fill_data);
        });
    }
    if (res == VK_SUCCESS) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
        if (it != dstate->buffers.end()) it->second.latest_valid_device = target_dev;
    }
    return res;
}

VkResult replay_update_op(DeviceState* dstate, VkQueue primary_queue, const RecordedOp& op) {
    uint32_t target_dev = 0;
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
        if (it == dstate->buffers.end()) return VK_ERROR_UNKNOWN;
        target_dev = it->second.owner_device;
    }
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkResult res = materialize_buffer_on_device(dstate, primary_queue, op.dst_buffer, target_dev, &real_buf);
    if (res != VK_SUCCESS) return res;

    if (target_dev == 0) {
        res = primary_submit_one_shot(dstate, primary_queue, [&](VkCommandBuffer cmd) {
            dstate->next.CmdUpdateBuffer(
                cmd, real_buf, op.fill_offset,
                static_cast<VkDeviceSize>(op.update_bytes.size()), op.update_bytes.data()
            );
        });
    } else {
        res = secondary_submit_one_shot(dstate, target_dev, [&](VkCommandBuffer cmd) {
            vkCmdUpdateBuffer(
                cmd, real_buf, op.fill_offset,
                static_cast<VkDeviceSize>(op.update_bytes.size()), op.update_bytes.data()
            );
        });
    }
    if (res == VK_SUCCESS) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
        if (it != dstate->buffers.end()) it->second.latest_valid_device = target_dev;
    }
    return res;
}

VkResult execute_secondary_dispatch_indirect(
    DeviceState* dstate,
    VkQueue primary_queue,
    uint32_t exec_dev,
    const PreparedDispatch& pd
) {
    if (!ensure_secondary_mgr(dstate)) return VK_ERROR_INITIALIZATION_FAILED;
    flush_secondary_device_slot(dstate, exec_dev);
    auto& dev = dstate->secondary_mgr->device(exec_dev);

    VkBuffer real_indirect = VK_NULL_HANDLE;
    VkResult r = materialize_buffer_on_device(
        dstate, primary_queue, pd.op->indirect_buffer, exec_dev, &real_indirect
    );
    if (r != VK_SUCCESS) return r;

    std::vector<VkBuffer> bufs(pd.bound_ops.size(), VK_NULL_HANDLE);
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(pd.bound_ops.size());
    for (size_t i = 0; i < pd.bound_ops.size(); ++i) {
        const auto& bo = pd.bound_ops[i];
        r = materialize_buffer_on_device(dstate, primary_queue, bo.orig_buf, exec_dev, &bufs[i]);
        if (r != VK_SUCCESS) return r;

        VkDescriptorSetLayoutBinding b{};
        b.binding = bo.binding;
        b.descriptorType = bo.type;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(b);
    }

    MirroredPipeline mp{};
    r = get_or_create_mirrored_pipeline(dstate, pd.op->pipeline, exec_dev, bindings, &mp);
    if (r != VK_SUCCESS) return r;

    auto& slot = *dstate->secondary_exec_slots.at(exec_dev);
    std::lock_guard<std::mutex> slock(slot.mu);

    if (slot.cmd == VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = dev.compute_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        r = vkAllocateCommandBuffers(dev.device, &cbai, &slot.cmd);
        if (r != VK_SUCCESS) return r;
    }
    if (slot.fence == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        r = vkCreateFence(dev.device, &fci, nullptr, &slot.fence);
        if (r != VK_SUCCESS) return r;
    } else {
        vkResetFences(dev.device, 1, &slot.fence);
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (!mp.uses_push_descriptor) {
        const uint32_t needed_descs = std::max<uint32_t>(1u, static_cast<uint32_t>(pd.bound_ops.size()));
        if (slot.dpool == VK_NULL_HANDLE || slot.dpool_max_sets < 1 || slot.dpool_max_descs < needed_descs) {
            if (slot.dpool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(dev.device, slot.dpool, nullptr);
                slot.dpool = VK_NULL_HANDLE;
            }
            const uint32_t alloc_sets = 64u;
            const uint32_t alloc_descs = std::max<uint32_t>(needed_descs, 256u);
            VkDescriptorPoolSize dps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, alloc_descs };
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets = alloc_sets;
            dpci.poolSizeCount = 1;
            dpci.pPoolSizes = &dps;
            r = vkCreateDescriptorPool(dev.device, &dpci, nullptr, &slot.dpool);
            if (r != VK_SUCCESS) return r;
            slot.dpool_max_sets = alloc_sets;
            slot.dpool_max_descs = alloc_descs;
        } else {
            r = vkResetDescriptorPool(dev.device, slot.dpool, 0);
            if (r != VK_SUCCESS) return r;
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = slot.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &mp.dsl;
        r = vkAllocateDescriptorSets(dev.device, &dsai, &dset);
        if (r != VK_SUCCESS) return r;
    }

    std::vector<VkDescriptorBufferInfo> dbis(pd.bound_ops.size());
    std::vector<VkWriteDescriptorSet> writes(pd.bound_ops.size());
    for (size_t i = 0; i < pd.bound_ops.size(); ++i) {
        dbis[i].buffer = bufs[i];
        dbis[i].offset = pd.bound_ops[i].offset;
        dbis[i].range = pd.bound_ops[i].effective_size;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = mp.uses_push_descriptor ? VK_NULL_HANDLE : dset;
        writes[i].dstBinding = pd.bound_ops[i].binding;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = pd.bound_ops[i].type;
        writes[i].pBufferInfo = &dbis[i];
    }
    if (!mp.uses_push_descriptor && !writes.empty()) {
        vkUpdateDescriptorSets(dev.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    {
        std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
        vkResetCommandBuffer(slot.cmd, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        r = vkBeginCommandBuffer(slot.cmd, &bi);
        if (r != VK_SUCCESS) return r;

        vkCmdBindPipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mp.pipe);
        if (mp.uses_push_descriptor) {
            if (!writes.empty()) {
                dev.pfn_cmd_push_descriptor_set(
                    slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mp.pl,
                    0, static_cast<uint32_t>(writes.size()), writes.data()
                );
            }
        } else {
            vkCmdBindDescriptorSets(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mp.pl, 0, 1, &dset, 0, nullptr);
        }
        if (!pd.op->push_constants.empty()) {
            vkCmdPushConstants(
                slot.cmd, mp.pl, VK_SHADER_STAGE_COMPUTE_BIT,
                0, static_cast<uint32_t>(pd.op->push_constants.size()),
                pd.op->push_constants.data()
            );
        }
        vkCmdDispatchIndirect(slot.cmd, real_indirect, pd.op->indirect_offset);
        vkEndCommandBuffer(slot.cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &slot.cmd;
        r = vkQueueSubmit(dev.compute_queue, 1, &si, slot.fence);
        if (r == VK_SUCCESS) {
            r = vkWaitForFences(dev.device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
        }
    }

    if (r == VK_SUCCESS) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (const auto& bo : pd.bound_ops) {
            if (!bo.is_pinned_weight) {
                auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(bo.orig_buf));
                if (it != dstate->buffers.end()) {
                    it->second.latest_valid_device = exec_dev;
                }
            }
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Intercepted Instance Functions
// ---------------------------------------------------------------------------

static size_t json_find_top_level_value_pos(const std::string& json, const std::string& key) {
    int brace_depth = 0;
    int bracket_depth = 0;
    size_t i = 0;
    const size_t n = json.size();
    while (i < n) {
        const char c = json[i];
        if (c == '"') {
            ++i;
            std::string decoded;
            while (i < n) {
                if (json[i] == '\\' && i + 1 < n) {
                    decoded.push_back(json[i + 1]);
                    i += 2;
                    continue;
                }
                if (json[i] == '"') {
                    ++i;
                    break;
                }
                decoded.push_back(json[i]);
                ++i;
            }
            if (brace_depth == 1 && bracket_depth == 0) {
                size_t k = i;
                while (k < n && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) {
                    ++k;
                }
                if (k < n && json[k] == ':' && decoded == key) {
                    ++k;
                    while (k < n && (json[k] == ' ' || json[k] == '\t' || json[k] == '\n' || json[k] == '\r')) {
                        ++k;
                    }
                    return k;
                }
            }
            continue;
        }
        if (c == '{') ++brace_depth;
        else if (c == '}') --brace_depth;
        else if (c == '[') ++bracket_depth;
        else if (c == ']') --bracket_depth;
        ++i;
    }
    return std::string::npos;
}

static std::string json_extract_scalar(const std::string& json, const std::string& key) {
    size_t pos = json_find_top_level_value_pos(json, key);
    if (pos == std::string::npos || pos >= json.size()) return "";
    if (json[pos] == '"') {
        std::string out;
        size_t i = pos + 1;
        while (i < json.size()) {
            if (json[i] == '\\' && i + 1 < json.size()) {
                out.push_back(json[i + 1]);
                i += 2;
                continue;
            }
            if (json[i] == '"') break;
            out.push_back(json[i]);
            ++i;
        }
        return out;
    }
    size_t end = pos;
    while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != '\n' && json[end] != '\r') {
        ++end;
    }
    std::string val = json.substr(pos, end - pos);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
    return val;
}

static void ensure_dir_recursive(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            mkdir(cur.c_str(), 0755);
        }
    }
    mkdir(path.c_str(), 0755);
}

static std::string resolve_vkpool_state_dir() {
    if (const char* xr = std::getenv("XDG_RUNTIME_DIR"); xr && *xr) {
        return std::string(xr) + "/vkpool";
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::string(home) + "/.local/state/vkpool";
    }
    return "/tmp/vkpool";
}

static std::string get_process_short_name() {
    std::ifstream cf("/proc/self/comm");
    std::string comm;
    if (cf.is_open()) {
        std::getline(cf, comm);
        while (!comm.empty() && (comm.back() == '\n' || comm.back() == '\r')) comm.pop_back();
    }
    return comm.empty() ? "unknown" : comm;
}

static uint64_t read_other_pids_vram_used() {
    const std::string pids_dir = resolve_vkpool_state_dir() + "/pids";
    DIR* dir = opendir(pids_dir.c_str());
    if (!dir) return 0;
    const pid_t self_pid = getpid();
    uint64_t total = 0;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        if (std::strncmp(ent->d_name, "pid_", 4) != 0) continue;
        char* end = nullptr;
        long p = std::strtol(ent->d_name + 4, &end, 10);
        if (p <= 0 || !end || std::strcmp(end, ".json") != 0) continue;
        const pid_t other = static_cast<pid_t>(p);
        if (other == self_pid) continue;
        const std::string fpath = pids_dir + "/" + ent->d_name;
        if (kill(other, 0) != 0 && errno == ESRCH) {
            std::remove(fpath.c_str());
            continue;
        }
        std::ifstream f(fpath);
        if (!f.is_open()) continue;
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string v = json_extract_scalar(content, "vram_used");
        if (!v.empty()) {
            total += static_cast<uint64_t>(std::strtoull(v.c_str(), nullptr, 10));
        }
    }
    closedir(dir);
    return total;
}

static void write_pid_telemetry(DeviceState* dstate, bool force) {
    if (!dstate || dstate->pid_telemetry_path.empty()) return;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
    if (!force) {
        int64_t prev = dstate->last_telemetry_ms.load(std::memory_order_relaxed);
        if (now_ms - prev < 500) return;
        if (!dstate->last_telemetry_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
            return;
        }
    } else {
        dstate->last_telemetry_ms.store(now_ms, std::memory_order_relaxed);
    }

    const uint64_t vram_used = dstate->planner ? dstate->planner->total_used_vram() : 0;
    const uint64_t host_used = dstate->planner ? dstate->planner->host_overflow_used() : 0;
    const uint64_t dispatches = dstate->total_dispatches.load(std::memory_order_relaxed);
    const uint64_t transfers = dstate->cross_gpu_transfers.load(std::memory_order_relaxed);
    const long long wall_s = static_cast<long long>(std::time(nullptr));

    std::string app = get_process_short_name();
    for (char& c : app) {
        if (c == '"' || c == '\\') c = '_';
    }
    const std::string tmp_path = dstate->pid_telemetry_path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "w");
    if (!f) return;
    std::fprintf(
        f,
        "{\"pid\":%lld,\"app\":\"%s\",\"vram_used\":%llu,\"host_overflow_used\":%llu,"
        "\"dispatches\":%llu,\"cross_gpu_transfers\":%llu,\"ts\":%lld}\n",
        static_cast<long long>(getpid()),
        app.c_str(),
        static_cast<unsigned long long>(vram_used),
        static_cast<unsigned long long>(host_used),
        static_cast<unsigned long long>(dispatches),
        static_cast<unsigned long long>(transfers),
        wall_s
    );
    std::fclose(f);
    std::rename(tmp_path.c_str(), dstate->pid_telemetry_path.c_str());
}

static std::vector<std::string> json_extract_string_array(const std::string& json, const std::string& key) {
    std::vector<std::string> out;
    size_t pos = json_find_top_level_value_pos(json, key);
    if (pos == std::string::npos || pos >= json.size() || json[pos] != '[') return out;
    size_t i = pos + 1;
    while (i < json.size()) {
        if (json[i] == ']') break;
        if (json[i] == '"') {
            ++i;
            std::string item;
            while (i < json.size()) {
                if (json[i] == '\\' && i + 1 < json.size()) {
                    item.push_back(json[i + 1]);
                    i += 2;
                    continue;
                }
                if (json[i] == '"') {
                    ++i;
                    break;
                }
                item.push_back(json[i]);
                ++i;
            }
            if (!item.empty()) out.push_back(std::move(item));
            continue;
        }
        ++i;
    }
    return out;
}

static bool glob_match(const char* pat, const char* str) {
    while (*pat) {
        if (*pat == '*') {
            while (*pat == '*') ++pat;
            if (!*pat) return true;
            while (*str) {
                if (glob_match(pat, str)) return true;
                ++str;
            }
            return false;
        }
        if (!*str || (*pat != '?' && *pat != *str)) return false;
        ++pat;
        ++str;
    }
    return *str == '\0';
}

static bool matches_app_list(
    const std::vector<std::string>& list,
    const std::string& comm,
    const std::string& exe_path,
    const std::string& exe_base,
    const std::string& cmdline_joined
) {
    for (const auto& entry : list) {
        if (entry.empty()) continue;
        if (entry.find('*') != std::string::npos || entry.find('?') != std::string::npos) {
            if ((!comm.empty() && glob_match(entry.c_str(), comm.c_str())) ||
                (!exe_base.empty() && glob_match(entry.c_str(), exe_base.c_str())) ||
                (!exe_path.empty() && glob_match(entry.c_str(), exe_path.c_str())) ||
                (!cmdline_joined.empty() && glob_match(entry.c_str(), cmdline_joined.c_str()))) {
                return true;
            }
        } else {
            if (entry == comm || entry == exe_base || entry == exe_path) return true;
            if (!cmdline_joined.empty()) {
                size_t pos = 0;
                while (pos < cmdline_joined.size()) {
                    while (pos < cmdline_joined.size() && cmdline_joined[pos] == ' ') ++pos;
                    if (pos >= cmdline_joined.size()) break;
                    size_t end = cmdline_joined.find(' ', pos);
                    if (end == std::string::npos) end = cmdline_joined.size();
                    std::string tok = cmdline_joined.substr(pos, end - pos);
                    size_t sl = tok.rfind('/');
                    std::string tok_base = (sl != std::string::npos) ? tok.substr(sl + 1) : tok;
                    if (entry == tok || entry == tok_base) return true;
                    pos = end + 1;
                }
            }
        }
    }
    return false;
}

static void append_layer_log(const std::string& log_path, const std::string& msg) {
    if (log_path.empty()) return;
    const size_t slash = log_path.rfind('/');
    if (slash != std::string::npos && slash > 0) {
        std::string dir = log_path.substr(0, slash);
        for (size_t i = 1; i <= dir.size(); ++i) {
            if (i == dir.size() || dir[i] == '/') {
                std::string sub = dir.substr(0, i);
                if (!sub.empty()) mkdir(sub.c_str(), 0755);
            }
        }
    }
    struct stat st{};
    if (stat(log_path.c_str(), &st) == 0 && st.st_size > 5 * 1024 * 1024) {
        std::string rotated = log_path + ".1";
        std::rename(log_path.c_str(), rotated.c_str());
    }
    std::ofstream out(log_path, std::ios::app);
    if (!out.is_open()) return;
    std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&now, &tm_now);
    char tbuf[32]{};
    std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%S", &tm_now);
    const std::string line =
        std::string("[") + tbuf + "] [layer pid=" + std::to_string(static_cast<long>(getpid())) + "] " + msg + "\n";
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
}

static bool apply_layer_config_and_check_bypass() {
    if (const char* dis = std::getenv("VKPOOL_DISABLE"); dis && std::strcmp(dis, "1") == 0) {
        return true;
    }
    const bool force_enable =
        (std::getenv("VKPOOL_FORCE_ENABLE") && std::strcmp(std::getenv("VKPOOL_FORCE_ENABLE"), "1") == 0);

    std::string cfg_path;
    if (const char* env_cfg = std::getenv("VKPOOL_CONFIG"); env_cfg && env_cfg[0] != '\0') {
        cfg_path = env_cfg;
    } else if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0] != '\0') {
        cfg_path = std::string(xdg) + "/vkpool/config.json";
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        cfg_path = std::string(home) + "/.config/vkpool/config.json";
    }

    std::ifstream f(cfg_path);
    if (!f.is_open() && cfg_path != "/etc/vkpool/config.json") {
        f.open("/etc/vkpool/config.json");
    }
    if (!f.is_open()) {
        return false; // No config file -> default active
    }
    std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    // Determine process identity (comm + exe + full cmdline for scripts/Wine/Electron)
    std::string comm;
    {
        std::ifstream cf("/proc/self/comm");
        if (cf.is_open()) std::getline(cf, comm);
    }
    std::string exe_path;
    std::string exe_base;
    {
        char buf[4096]{};
        ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            exe_path.assign(buf, static_cast<size_t>(n));
            size_t sl = exe_path.rfind('/');
            exe_base = (sl != std::string::npos) ? exe_path.substr(sl + 1) : exe_path;
        }
    }
    std::string cmdline_joined;
    {
        std::ifstream clf("/proc/self/cmdline", std::ios::binary);
        if (clf.is_open()) {
            std::string raw((std::istreambuf_iterator<char>(clf)), std::istreambuf_iterator<char>());
            for (char& ch : raw) {
                if (ch == '\0') ch = ' ';
            }
            cmdline_joined = std::move(raw);
        }
    }

    const std::string enabled_s = json_extract_scalar(json, "enabled");
    const std::string mode = json_extract_scalar(json, "mode");
    const auto allowlist = json_extract_string_array(json, "allowlist");
    const auto denylist = json_extract_string_array(json, "denylist");

    bool bypass = false;
    if (!force_enable) {
        if (enabled_s == "false" || mode == "disabled") {
            bypass = true;
        } else if (mode == "allowlist") {
            bypass = !matches_app_list(allowlist, comm, exe_path, exe_base, cmdline_joined);
        } else if (mode == "denylist" || mode.empty()) {
            if (matches_app_list(denylist, comm, exe_path, exe_base, cmdline_joined)) bypass = true;
        }
    }

    auto set_default_env = [&](const char* env_name, const std::string& val) {
        if (!val.empty()) setenv(env_name, val.c_str(), 0);
    };

    auto apply_matching_profile = [&]() {
        const size_t ppos = json.find("\"profiles\"");
        if (ppos == std::string::npos) return;
        size_t lb = json.find('{', ppos + 10);
        if (lb == std::string::npos) return;
        auto find_matching_brace = [&](size_t open_pos) -> size_t {
            int depth = 0;
            bool in_str = false;
            bool esc = false;
            for (size_t i = open_pos; i < json.size(); ++i) {
                char c = json[i];
                if (esc) { esc = false; continue; }
                if (c == '\\' && in_str) { esc = true; continue; }
                if (c == '"') { in_str = !in_str; continue; }
                if (in_str) continue;
                if (c == '{') ++depth;
                else if (c == '}' && --depth == 0) return i;
            }
            return std::string::npos;
        };
        const size_t rb = find_matching_brace(lb);
        if (rb == std::string::npos) return;

        size_t cur = lb + 1;
        while (cur < rb) {
            size_t q1 = json.find('"', cur);
            if (q1 == std::string::npos || q1 >= rb) break;
            size_t q2 = json.find('"', q1 + 1);
            if (q2 == std::string::npos || q2 >= rb) break;
            std::string pattern = json.substr(q1 + 1, q2 - q1 - 1);
            size_t obj_open = json.find('{', q2 + 1);
            if (obj_open == std::string::npos || obj_open >= rb) break;
            size_t obj_close = find_matching_brace(obj_open);
            if (obj_close == std::string::npos || obj_close > rb) break;
            cur = obj_close + 1;

            if (!matches_app_list({pattern}, comm, exe_path, exe_base, cmdline_joined)) continue;
            const std::string pjson = json.substr(obj_open, obj_close - obj_open + 1);
            set_default_env("VKPOOL_WATERMARK", json_extract_scalar(pjson, "watermark"));
            set_default_env("VKPOOL_HOST_RESERVE_MB", json_extract_scalar(pjson, "host_reserve_mb"));
            const std::string pho = json_extract_scalar(pjson, "host_overflow");
            if (pho == "true" || pho == "1") set_default_env("VKPOOL_HOST_OVERFLOW", "1");
            else if (pho == "false" || pho == "0") set_default_env("VKPOOL_HOST_OVERFLOW", "0");

            const size_t epos = pjson.find("\"env\"");
            if (epos != std::string::npos) {
                size_t elb = pjson.find('{', epos + 5);
                if (elb != std::string::npos) {
                    int edepth = 0;
                    bool estr = false, eesc = false;
                    size_t erb = std::string::npos;
                    for (size_t i = elb; i < pjson.size(); ++i) {
                        char c = pjson[i];
                        if (eesc) { eesc = false; continue; }
                        if (c == '\\' && estr) { eesc = true; continue; }
                        if (c == '"') { estr = !estr; continue; }
                        if (estr) continue;
                        if (c == '{') ++edepth;
                        else if (c == '}' && --edepth == 0) { erb = i; break; }
                    }
                    if (erb != std::string::npos) {
                        size_t ec = elb + 1;
                        while (ec < erb) {
                            size_t k1 = pjson.find('"', ec);
                            if (k1 == std::string::npos || k1 >= erb) break;
                            size_t k2 = pjson.find('"', k1 + 1);
                            if (k2 == std::string::npos || k2 >= erb) break;
                            size_t v1 = pjson.find('"', k2 + 1);
                            if (v1 == std::string::npos || v1 >= erb) break;
                            size_t v2 = pjson.find('"', v1 + 1);
                            if (v2 == std::string::npos || v2 >= erb) break;
                            std::string ek = pjson.substr(k1 + 1, k2 - k1 - 1);
                            std::string ev = pjson.substr(v1 + 1, v2 - v1 - 1);
                            set_default_env(ek.c_str(), ev);
                            ec = v2 + 1;
                        }
                    }
                }
            }
            break;
        }
    };
    if (!bypass) apply_matching_profile();

    const std::string wm = json_extract_scalar(json, "watermark");
    const std::string ho = json_extract_scalar(json, "host_overflow");
    const std::string mp = json_extract_scalar(json, "memory_priority");
    const std::string p2p = json_extract_scalar(json, "dmabuf_p2p");
    const std::string sim = json_extract_scalar(json, "simulate_multi_gpu");
    const std::string cdir = json_extract_scalar(json, "cache_dir");
    set_default_env("VKPOOL_WATERMARK", wm);
    if (ho == "true" || ho == "1") set_default_env("VKPOOL_HOST_OVERFLOW", "1");
    else if (ho == "false" || ho == "0") set_default_env("VKPOOL_HOST_OVERFLOW", "0");
    if (mp == "true" || mp == "1") set_default_env("VKPOOL_MEMORY_PRIORITY", "1");
    else if (mp == "false" || mp == "0") set_default_env("VKPOOL_MEMORY_PRIORITY", "0");
    if (p2p == "true" || p2p == "1") set_default_env("VKPOOL_DMABUF_P2P", "1");
    else if (p2p == "false" || p2p == "0") set_default_env("VKPOOL_DMABUF_P2P", "0");
    if (!sim.empty() && sim != "0") set_default_env("VKPOOL_SIMULATE_MULTI_GPU", sim);
    set_default_env("VKPOOL_CACHE_DIR", cdir);

    const std::string log_en = json_extract_scalar(json, "log_enabled");
    if (log_en == "true" || log_en == "1") {
        std::string log_path = json_extract_scalar(json, "log_file");
        if (log_path.empty()) {
            if (const char* xdg_state = std::getenv("XDG_STATE_HOME"); xdg_state && xdg_state[0] != '\0') {
                log_path = std::string(xdg_state) + "/vkpool/vkpool.log";
            } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                log_path = std::string(home) + "/.local/state/vkpool/vkpool.log";
            }
        }
        append_layer_log(
            log_path,
            std::string(bypass ? "BYPASS" : "ATTACH") + " app='" +
                (!exe_base.empty() ? exe_base : comm) + "' mode=" + (mode.empty() ? "all" : mode)
        );
    }
    return bypass;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateInstance(
    const VkInstanceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkInstance* pInstance
) {
    auto* chain_info = reinterpret_cast<VkLayerInstanceCreateInfo*>(
        const_cast<void*>(pCreateInfo->pNext)
    );
    while (chain_info &&
           !(chain_info->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
             chain_info->function == VK_LAYER_LINK_INFO)) {
        chain_info = reinterpret_cast<VkLayerInstanceCreateInfo*>(
            const_cast<void*>(chain_info->pNext)
        );
    }
    if (!chain_info || !chain_info->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain_info->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain_info->u.pLayerInfo = chain_info->u.pLayerInfo->pNext;

    auto next_create = reinterpret_cast<PFN_vkCreateInstance>(next_gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!next_create) return VK_ERROR_INITIALIZATION_FAILED;

    const bool is_internal_core =
        g_in_internal_init ||
        (pCreateInfo && pCreateInfo->pApplicationInfo && pCreateInfo->pApplicationInfo->pEngineName &&
         std::strcmp(pCreateInfo->pApplicationInfo->pEngineName, "vkpool_core") == 0);
    const bool bypass = is_internal_core ? true : apply_layer_config_and_check_bypass();

    VkResult res = next_create(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    auto state = std::make_unique<InstanceState>();
    state->instance = *pInstance;
    state->bypass = bypass;
    state->next.GetInstanceProcAddr = next_gipa;
    state->next.DestroyInstance =
        reinterpret_cast<PFN_vkDestroyInstance>(next_gipa(*pInstance, "vkDestroyInstance"));
    state->next.EnumeratePhysicalDevices =
        reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(next_gipa(*pInstance, "vkEnumeratePhysicalDevices"));
    state->next.EnumeratePhysicalDeviceGroups =
        reinterpret_cast<PFN_vkEnumeratePhysicalDeviceGroups>(
            next_gipa(*pInstance, "vkEnumeratePhysicalDeviceGroups")
        );
    state->next.EnumeratePhysicalDeviceGroupsKHR =
        reinterpret_cast<PFN_vkEnumeratePhysicalDeviceGroupsKHR>(
            next_gipa(*pInstance, "vkEnumeratePhysicalDeviceGroupsKHR")
        );
    state->next.GetPhysicalDeviceProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(next_gipa(*pInstance, "vkGetPhysicalDeviceProperties"));
    state->next.GetPhysicalDeviceProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(next_gipa(*pInstance, "vkGetPhysicalDeviceProperties2"));
    state->next.GetPhysicalDeviceFeatures =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures"));
    state->next.GetPhysicalDeviceFeatures2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(next_gipa(*pInstance, "vkGetPhysicalDeviceFeatures2"));
    state->next.GetPhysicalDeviceMemoryProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties")
        );
    state->next.GetPhysicalDeviceMemoryProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
            next_gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties2")
        );
    state->next.GetPhysicalDeviceQueueFamilyProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            next_gipa(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties")
        );
    state->next.CreateDevice =
        reinterpret_cast<PFN_vkCreateDevice>(next_gipa(*pInstance, "vkCreateDevice"));

    {
        std::lock_guard<std::mutex> lock(g_global_mutex);
        g_instances[dispatch_key(*pInstance)] = std::move(state);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks* pAllocator
) {
    if (!instance) return;
    PFN_vkDestroyInstance next_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_global_mutex);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) {
            next_destroy = it->second->next.DestroyInstance;
            g_instances.erase(it);
            g_instance_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    if (next_destroy) next_destroy(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_EnumeratePhysicalDevices(
    VkInstance instance,
    uint32_t* pPhysicalDeviceCount,
    VkPhysicalDevice* pPhysicalDevices
) {
    InstanceState* inst = get_instance_state(instance);
    if (!inst) return VK_ERROR_INITIALIZATION_FAILED;

    if (inst->bypass) {
        return inst->next.EnumeratePhysicalDevices(instance, pPhysicalDeviceCount, pPhysicalDevices);
    }

    ensure_enumerated(inst);
    if (inst->virtual_phys == VK_NULL_HANDLE) {
        *pPhysicalDeviceCount = 0;
        return VK_SUCCESS;
    }

    if (!pPhysicalDevices) {
        *pPhysicalDeviceCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceCount == 0) {
        return VK_INCOMPLETE;
    }
    pPhysicalDevices[0] = inst->virtual_phys;
    *pPhysicalDeviceCount = 1;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_EnumeratePhysicalDeviceGroups(
    VkInstance instance,
    uint32_t* pPhysicalDeviceGroupCount,
    VkPhysicalDeviceGroupProperties* pPhysicalDeviceGroupProperties
) {
    InstanceState* inst = get_instance_state(instance);
    if (!inst || !pPhysicalDeviceGroupCount) return VK_ERROR_INITIALIZATION_FAILED;

    if (inst->bypass) {
        if (inst->next.EnumeratePhysicalDeviceGroups) {
            return inst->next.EnumeratePhysicalDeviceGroups(
                instance, pPhysicalDeviceGroupCount, pPhysicalDeviceGroupProperties
            );
        }
        if (inst->next.EnumeratePhysicalDeviceGroupsKHR) {
            return inst->next.EnumeratePhysicalDeviceGroupsKHR(
                instance, pPhysicalDeviceGroupCount, pPhysicalDeviceGroupProperties
            );
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    ensure_enumerated(inst);
    if (inst->virtual_phys == VK_NULL_HANDLE) {
        *pPhysicalDeviceGroupCount = 0;
        return VK_SUCCESS;
    }

    if (!pPhysicalDeviceGroupProperties) {
        *pPhysicalDeviceGroupCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceGroupCount == 0) {
        return VK_INCOMPLETE;
    }

    void* saved_pnext = pPhysicalDeviceGroupProperties[0].pNext;
    pPhysicalDeviceGroupProperties[0] = VkPhysicalDeviceGroupProperties{};
    pPhysicalDeviceGroupProperties[0].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    pPhysicalDeviceGroupProperties[0].pNext = saved_pnext;
    pPhysicalDeviceGroupProperties[0].physicalDeviceCount = 1;
    pPhysicalDeviceGroupProperties[0].physicalDevices[0] = inst->virtual_phys;
    pPhysicalDeviceGroupProperties[0].subsetAllocation = VK_FALSE;
    *pPhysicalDeviceGroupCount = 1;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties* pProperties
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst) return;
    if (inst->bypass) {
        inst->next.GetPhysicalDeviceProperties(physicalDevice, pProperties);
        return;
    }
    ensure_enumerated(inst);
    inst->next.GetPhysicalDeviceProperties(physicalDevice, pProperties);
    patch_physical_device_properties(inst, pProperties);
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst) return;
    if (inst->bypass) {
        if (inst->next.GetPhysicalDeviceProperties2) {
            inst->next.GetPhysicalDeviceProperties2(physicalDevice, pProperties);
        } else {
            inst->next.GetPhysicalDeviceProperties(physicalDevice, &pProperties->properties);
        }
        return;
    }
    ensure_enumerated(inst);
    if (inst->next.GetPhysicalDeviceProperties2) {
        inst->next.GetPhysicalDeviceProperties2(physicalDevice, pProperties);
    } else {
        inst->next.GetPhysicalDeviceProperties(physicalDevice, &pProperties->properties);
    }
    patch_physical_device_properties(inst, &pProperties->properties);

    // Intersect subgroup properties across all member GPUs when querying Properties2
    if (inst->members.size() > 1 && inst->next.GetPhysicalDeviceProperties2 && pProperties && pProperties->pNext) {
        for (size_t i = 1; i < inst->members.size(); ++i) {
            if (inst->members[i].handle == physicalDevice) continue;
            auto* cur = reinterpret_cast<VkBaseOutStructure*>(pProperties->pNext);
            while (cur) {
                if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
                    VkPhysicalDeviceSubgroupProperties sub{};
                    sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                    VkPhysicalDeviceProperties2 mprops{};
                    mprops.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                    mprops.pNext = &sub;
                    inst->next.GetPhysicalDeviceProperties2(inst->members[i].handle, &mprops);
                    auto* dst = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(cur);
                    dst->subgroupSize = std::min(dst->subgroupSize, sub.subgroupSize);
                    dst->supportedStages &= sub.supportedStages;
                    dst->supportedOperations &= sub.supportedOperations;
                    dst->quadOperationsInAllStages &= sub.quadOperationsInAllStages;
                } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES) {
                    VkPhysicalDeviceSubgroupSizeControlProperties ssc{};
                    ssc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
                    VkPhysicalDeviceProperties2 mprops{};
                    mprops.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                    mprops.pNext = &ssc;
                    inst->next.GetPhysicalDeviceProperties2(inst->members[i].handle, &mprops);
                    auto* dst = reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlProperties*>(cur);
                    dst->minSubgroupSize = std::max(dst->minSubgroupSize, ssc.minSubgroupSize);
                    dst->maxSubgroupSize = std::min(dst->maxSubgroupSize, ssc.maxSubgroupSize);
                    dst->maxComputeWorkgroupSubgroups =
                        std::min(dst->maxComputeWorkgroupSubgroups, ssc.maxComputeWorkgroupSubgroups);
                    dst->requiredSubgroupSizeStages &= ssc.requiredSubgroupSizeStages;
                }
                cur = cur->pNext;
            }
        }
    }
}

namespace {
void intersect_vk_bool_block(VkBool32* dst, const VkBool32* src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = (dst[i] && src[i]) ? VK_TRUE : VK_FALSE;
    }
}
} // namespace

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures* pFeatures
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst || !pFeatures || !inst->next.GetPhysicalDeviceFeatures) return;
    if (inst->bypass) {
        inst->next.GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
        return;
    }
    ensure_enumerated(inst);
    inst->next.GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
    for (size_t i = 1; i < inst->members.size(); ++i) {
        if (inst->members[i].handle == physicalDevice) continue;
        VkPhysicalDeviceFeatures mf{};
        inst->next.GetPhysicalDeviceFeatures(inst->members[i].handle, &mf);
        intersect_vk_bool_block(
            reinterpret_cast<VkBool32*>(pFeatures),
            reinterpret_cast<const VkBool32*>(&mf),
            sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32)
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2* pFeatures
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst || !pFeatures) return;
    if (inst->bypass) {
        if (inst->next.GetPhysicalDeviceFeatures2) {
            inst->next.GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
        } else if (inst->next.GetPhysicalDeviceFeatures) {
            inst->next.GetPhysicalDeviceFeatures(physicalDevice, &pFeatures->features);
        }
        return;
    }
    ensure_enumerated(inst);
    if (inst->next.GetPhysicalDeviceFeatures2) {
        inst->next.GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    } else if (inst->next.GetPhysicalDeviceFeatures) {
        inst->next.GetPhysicalDeviceFeatures(physicalDevice, &pFeatures->features);
    }

    for (size_t i = 1; i < inst->members.size(); ++i) {
        if (inst->members[i].handle == physicalDevice) continue;
        VkPhysicalDeviceFeatures mf{};
        if (inst->next.GetPhysicalDeviceFeatures) {
            inst->next.GetPhysicalDeviceFeatures(inst->members[i].handle, &mf);
            intersect_vk_bool_block(
                reinterpret_cast<VkBool32*>(&pFeatures->features),
                reinterpret_cast<const VkBool32*>(&mf),
                sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32)
            );
        }
        if (!inst->next.GetPhysicalDeviceFeatures2 || !pFeatures->pNext) continue;

        auto* cur = reinterpret_cast<VkBaseOutStructure*>(pFeatures->pNext);
        while (cur) {
            auto intersect_struct = [&](auto* dst_typed, VkStructureType st) {
                using T = std::remove_pointer_t<decltype(dst_typed)>;
                T tmp{};
                tmp.sType = st;
                VkPhysicalDeviceFeatures2 mf2{};
                mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                mf2.pNext = &tmp;
                inst->next.GetPhysicalDeviceFeatures2(inst->members[i].handle, &mf2);
                const size_t hdr = sizeof(VkBaseOutStructure);
                const size_t bools = (sizeof(T) - hdr) / sizeof(VkBool32);
                intersect_vk_bool_block(
                    reinterpret_cast<VkBool32*>(reinterpret_cast<uint8_t*>(dst_typed) + hdr),
                    reinterpret_cast<const VkBool32*>(reinterpret_cast<const uint8_t*>(&tmp) + hdr),
                    bools
                );
            };

            switch (cur->sType) {
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceShaderFloat16Int8Features*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceDescriptorIndexingFeatures*>(cur), cur->sType);
                    break;
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(cur), cur->sType);
                    break;
#ifdef VK_KHR_cooperative_matrix
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(cur), cur->sType);
                    break;
#endif
                case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
                    intersect_struct(reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(cur), cur->sType);
                    break;
                default:
                    break;
            }
            cur = cur->pNext;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties* pMemoryProperties
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst) return;
    if (inst->bypass) {
        inst->next.GetPhysicalDeviceMemoryProperties(physicalDevice, pMemoryProperties);
        return;
    }
    ensure_enumerated(inst);
    inst->next.GetPhysicalDeviceMemoryProperties(physicalDevice, pMemoryProperties);
    patch_memory_properties(inst, pMemoryProperties);
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties2* pMemoryProperties
) {
    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst) return;
    if (inst->bypass) {
        if (inst->next.GetPhysicalDeviceMemoryProperties2) {
            inst->next.GetPhysicalDeviceMemoryProperties2(physicalDevice, pMemoryProperties);
        } else {
            inst->next.GetPhysicalDeviceMemoryProperties(physicalDevice, &pMemoryProperties->memoryProperties);
        }
        return;
    }
    ensure_enumerated(inst);
    if (inst->next.GetPhysicalDeviceMemoryProperties2) {
        inst->next.GetPhysicalDeviceMemoryProperties2(physicalDevice, pMemoryProperties);
    } else {
        inst->next.GetPhysicalDeviceMemoryProperties(physicalDevice, &pMemoryProperties->memoryProperties);
    }
    VkPhysicalDeviceMemoryProperties raw_mem_props = pMemoryProperties->memoryProperties;
    patch_memory_properties(inst, &pMemoryProperties->memoryProperties);

    if (inst->members.size() > 1 && pMemoryProperties) {
        const uint64_t combined_vram = sum_member_vram(inst);
        uint64_t other_dl = 0;
        const uint32_t target_heap = find_primary_vram_heap_index(raw_mem_props, &other_dl);
        uint64_t safe_host_avail = 0;
        const bool have_host_budget = query_safe_host_ram_bytes(&safe_host_avail);
        auto* next_struct = reinterpret_cast<VkBaseOutStructure*>(pMemoryProperties->pNext);
        while (next_struct) {
            if (next_struct->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                auto* budget = reinterpret_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(next_struct);
                for (uint32_t i = 0; i < pMemoryProperties->memoryProperties.memoryHeapCount; ++i) {
                    if (i == target_heap) {
                        budget->heapBudget[i] = (combined_vram > other_dl) ? (combined_vram - other_dl) : combined_vram;
                    } else if (!(pMemoryProperties->memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                               have_host_budget) {
                        budget->heapBudget[i] = std::min<uint64_t>(budget->heapBudget[i], safe_host_avail);
                    }
                }
            }
            next_struct = next_struct->pNext;
        }
    }
}

// ---------------------------------------------------------------------------
// Intercepted Device Creation, Memory, Buffers, Pipelines & Compute Dispatch
// ---------------------------------------------------------------------------

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDevice* pDevice
) {
    auto* chain_info = reinterpret_cast<VkLayerDeviceCreateInfo*>(
        const_cast<void*>(pCreateInfo->pNext)
    );
    while (chain_info &&
           !(chain_info->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
             chain_info->function == VK_LAYER_LINK_INFO)) {
        chain_info = reinterpret_cast<VkLayerDeviceCreateInfo*>(
            const_cast<void*>(chain_info->pNext)
        );
    }
    if (!chain_info || !chain_info->u.pLayerInfo) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain_info->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain_info->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain_info->u.pLayerInfo = chain_info->u.pLayerInfo->pNext;

    InstanceState* inst = get_instance_state(physicalDevice);
    if (!inst) return VK_ERROR_INITIALIZATION_FAILED;
    auto next_create_dev = reinterpret_cast<PFN_vkCreateDevice>(next_gipa(inst->instance, "vkCreateDevice"));
    if (!next_create_dev) return VK_ERROR_INITIALIZATION_FAILED;

    if (inst->bypass) {
        VkResult bres = next_create_dev(physicalDevice, pCreateInfo, pAllocator, pDevice);
        if (bres == VK_SUCCESS && pDevice && *pDevice != VK_NULL_HANDLE) {
            auto bstate = std::make_unique<DeviceState>();
            bstate->primary_device = *pDevice;
            bstate->instance_state = inst;
            bstate->bypass = true;
            bstate->next.GetDeviceProcAddr = next_gdpa;
            bstate->next.DestroyDevice =
                reinterpret_cast<PFN_vkDestroyDevice>(next_gdpa(*pDevice, "vkDestroyDevice"));
            std::lock_guard<std::mutex> lock(g_global_mutex);
            g_devices[dispatch_key(*pDevice)] = std::move(bstate);
        }
        return bres;
    }

    ensure_enumerated(inst);

    VkResult res = next_create_dev(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    auto dstate = std::make_unique<DeviceState>();
    dstate->primary_device = *pDevice;
    dstate->instance_state = inst;
    dstate->primary_mem_props = inst->members[0].mem_props;
    if (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos) {
        dstate->primary_compute_qf = pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex;
    }
    if (pCreateInfo->ppEnabledExtensionNames) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
            if (pCreateInfo->ppEnabledExtensionNames[i] &&
                std::strcmp(pCreateInfo->ppEnabledExtensionNames[i], VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) == 0) {
                dstate->primary_has_memory_priority = true;
                break;
            }
        }
    }

#define LOAD_DEV_FN(field, name) \
    dstate->next.field = reinterpret_cast<PFN_vk##name>(next_gdpa(*pDevice, "vk" #name))

    dstate->next.GetDeviceProcAddr = next_gdpa;
    LOAD_DEV_FN(DestroyDevice, DestroyDevice);
    LOAD_DEV_FN(DeviceWaitIdle, DeviceWaitIdle);
    LOAD_DEV_FN(GetDeviceQueue, GetDeviceQueue);
    LOAD_DEV_FN(GetDeviceQueue2, GetDeviceQueue2);
    LOAD_DEV_FN(AllocateMemory, AllocateMemory);
    LOAD_DEV_FN(FreeMemory, FreeMemory);
    LOAD_DEV_FN(MapMemory, MapMemory);
    LOAD_DEV_FN(UnmapMemory, UnmapMemory);
    LOAD_DEV_FN(FlushMappedMemoryRanges, FlushMappedMemoryRanges);
    LOAD_DEV_FN(InvalidateMappedMemoryRanges, InvalidateMappedMemoryRanges);
    LOAD_DEV_FN(CreateBuffer, CreateBuffer);
    LOAD_DEV_FN(DestroyBuffer, DestroyBuffer);
    LOAD_DEV_FN(BindBufferMemory, BindBufferMemory);
    LOAD_DEV_FN(BindBufferMemory2, BindBufferMemory2);
    if (!dstate->next.BindBufferMemory2) LOAD_DEV_FN(BindBufferMemory2, BindBufferMemory2KHR);
    LOAD_DEV_FN(GetBufferMemoryRequirements, GetBufferMemoryRequirements);
    LOAD_DEV_FN(GetBufferMemoryRequirements2, GetBufferMemoryRequirements2);
    if (!dstate->next.GetBufferMemoryRequirements2) {
        LOAD_DEV_FN(GetBufferMemoryRequirements2, GetBufferMemoryRequirements2KHR);
    }

    LOAD_DEV_FN(CreateShaderModule, CreateShaderModule);
    LOAD_DEV_FN(DestroyShaderModule, DestroyShaderModule);
    LOAD_DEV_FN(CreateDescriptorSetLayout, CreateDescriptorSetLayout);
    LOAD_DEV_FN(DestroyDescriptorSetLayout, DestroyDescriptorSetLayout);
    LOAD_DEV_FN(CreatePipelineLayout, CreatePipelineLayout);
    LOAD_DEV_FN(DestroyPipelineLayout, DestroyPipelineLayout);
    LOAD_DEV_FN(CreateComputePipelines, CreateComputePipelines);
    LOAD_DEV_FN(DestroyPipeline, DestroyPipeline);
    LOAD_DEV_FN(CreateDescriptorPool, CreateDescriptorPool);
    LOAD_DEV_FN(DestroyDescriptorPool, DestroyDescriptorPool);
    LOAD_DEV_FN(ResetDescriptorPool, ResetDescriptorPool);
    LOAD_DEV_FN(AllocateDescriptorSets, AllocateDescriptorSets);
    LOAD_DEV_FN(UpdateDescriptorSets, UpdateDescriptorSets);
    LOAD_DEV_FN(CmdPushDescriptorSetKHR, CmdPushDescriptorSetKHR);
    LOAD_DEV_FN(CreateDescriptorUpdateTemplate, CreateDescriptorUpdateTemplate);
    if (!dstate->next.CreateDescriptorUpdateTemplate) {
        LOAD_DEV_FN(CreateDescriptorUpdateTemplate, CreateDescriptorUpdateTemplateKHR);
    }
    LOAD_DEV_FN(DestroyDescriptorUpdateTemplate, DestroyDescriptorUpdateTemplate);
    if (!dstate->next.DestroyDescriptorUpdateTemplate) {
        LOAD_DEV_FN(DestroyDescriptorUpdateTemplate, DestroyDescriptorUpdateTemplateKHR);
    }
    LOAD_DEV_FN(UpdateDescriptorSetWithTemplate, UpdateDescriptorSetWithTemplate);
    if (!dstate->next.UpdateDescriptorSetWithTemplate) {
        LOAD_DEV_FN(UpdateDescriptorSetWithTemplate, UpdateDescriptorSetWithTemplateKHR);
    }
    LOAD_DEV_FN(CmdPushDescriptorSetWithTemplateKHR, CmdPushDescriptorSetWithTemplateKHR);

    LOAD_DEV_FN(CreateCommandPool, CreateCommandPool);
    LOAD_DEV_FN(ResetCommandPool, ResetCommandPool);
    LOAD_DEV_FN(DestroyCommandPool, DestroyCommandPool);
    LOAD_DEV_FN(AllocateCommandBuffers, AllocateCommandBuffers);
    LOAD_DEV_FN(FreeCommandBuffers, FreeCommandBuffers);
    LOAD_DEV_FN(BeginCommandBuffer, BeginCommandBuffer);
    LOAD_DEV_FN(EndCommandBuffer, EndCommandBuffer);
    LOAD_DEV_FN(ResetCommandBuffer, ResetCommandBuffer);
    LOAD_DEV_FN(CmdBindPipeline, CmdBindPipeline);
    LOAD_DEV_FN(CmdBindDescriptorSets, CmdBindDescriptorSets);
    LOAD_DEV_FN(CmdPushConstants, CmdPushConstants);
    LOAD_DEV_FN(CmdDispatch, CmdDispatch);
    LOAD_DEV_FN(CmdDispatchIndirect, CmdDispatchIndirect);
    LOAD_DEV_FN(CmdCopyBuffer, CmdCopyBuffer);
    LOAD_DEV_FN(CmdCopyBuffer2, CmdCopyBuffer2);
    if (!dstate->next.CmdCopyBuffer2) LOAD_DEV_FN(CmdCopyBuffer2, CmdCopyBuffer2KHR);
    LOAD_DEV_FN(CmdCopyBufferToImage, CmdCopyBufferToImage);
    LOAD_DEV_FN(CmdCopyImageToBuffer, CmdCopyImageToBuffer);
    LOAD_DEV_FN(CmdFillBuffer, CmdFillBuffer);
    LOAD_DEV_FN(CmdUpdateBuffer, CmdUpdateBuffer);
    LOAD_DEV_FN(CmdPipelineBarrier, CmdPipelineBarrier);
    LOAD_DEV_FN(CmdPipelineBarrier2, CmdPipelineBarrier2);
    if (!dstate->next.CmdPipelineBarrier2) LOAD_DEV_FN(CmdPipelineBarrier2, CmdPipelineBarrier2KHR);
    LOAD_DEV_FN(CmdSetEvent, CmdSetEvent);
    LOAD_DEV_FN(CmdResetEvent, CmdResetEvent);
    LOAD_DEV_FN(CmdWaitEvents, CmdWaitEvents);
    LOAD_DEV_FN(CmdWaitEvents2, CmdWaitEvents2);
    if (!dstate->next.CmdWaitEvents2) LOAD_DEV_FN(CmdWaitEvents2, CmdWaitEvents2KHR);
    LOAD_DEV_FN(QueueSubmit, QueueSubmit);
    LOAD_DEV_FN(QueueSubmit2, QueueSubmit2);
    if (!dstate->next.QueueSubmit2) LOAD_DEV_FN(QueueSubmit2, QueueSubmit2KHR);
    LOAD_DEV_FN(QueueWaitIdle, QueueWaitIdle);
    LOAD_DEV_FN(CreateFence, CreateFence);
    LOAD_DEV_FN(DestroyFence, DestroyFence);
    LOAD_DEV_FN(WaitForFences, WaitForFences);
    LOAD_DEV_FN(ResetFences, ResetFences);
    LOAD_DEV_FN(CreateSemaphore, CreateSemaphore);
    LOAD_DEV_FN(DestroySemaphore, DestroySemaphore);
    LOAD_DEV_FN(WaitSemaphores, WaitSemaphores);
    if (!dstate->next.WaitSemaphores) LOAD_DEV_FN(WaitSemaphores, WaitSemaphoresKHR);
    LOAD_DEV_FN(SignalSemaphore, SignalSemaphore);
    if (!dstate->next.SignalSemaphore) LOAD_DEV_FN(SignalSemaphore, SignalSemaphoreKHR);
    LOAD_DEV_FN(GetSemaphoreCounterValue, GetSemaphoreCounterValue);
    if (!dstate->next.GetSemaphoreCounterValue) {
        LOAD_DEV_FN(GetSemaphoreCounterValue, GetSemaphoreCounterValueKHR);
    }
    LOAD_DEV_FN(GetBufferDeviceAddress, GetBufferDeviceAddress);
    if (!dstate->next.GetBufferDeviceAddress) {
        LOAD_DEV_FN(GetBufferDeviceAddress, GetBufferDeviceAddressKHR);
    }
#undef LOAD_DEV_FN

    auto query_drm_temp_c = [](uint32_t card_idx) -> int {
        std::string hwmon_base = "/sys/class/drm/card" + std::to_string(card_idx) + "/device/hwmon";
        DIR* dir = opendir(hwmon_base.c_str());
        if (!dir) return -1;
        int temp_c = -1;
        struct dirent* ent = nullptr;
        while ((ent = readdir(dir)) != nullptr) {
            if (ent->d_name[0] == '.') continue;
            std::string tpath = hwmon_base + "/" + ent->d_name + "/temp1_input";
            FILE* tf = std::fopen(tpath.c_str(), "r");
            if (tf) {
                long milli = 0;
                if (std::fscanf(tf, "%ld", &milli) == 1 && milli > 0) {
                    temp_c = static_cast<int>(milli / 1000L);
                }
                std::fclose(tf);
                if (temp_c >= 0) break;
            }
        }
        closedir(dir);
        return temp_c;
    };

    dstate->member_count = static_cast<uint32_t>(std::max<size_t>(1, inst->members.size()));
    std::vector<vkpool::PlacementPlanner::DeviceBudget> budgets;
    budgets.reserve(dstate->member_count);
    const int throttle_c = static_cast<int>(read_env_u32("VKPOOL_THERMAL_THROTTLE_C", 85));
    bool any_hot_gpu = false;
    for (uint32_t i = 0; i < dstate->member_count; ++i) {
        vkpool::PlacementPlanner::DeviceBudget b{};
        b.device_index = i;
        b.total_vram_bytes = inst->members[i].vram_bytes;
        b.used_vram_bytes = 0;
        b.max_allocation_bytes = b.total_vram_bytes;
        const int t_c = query_drm_temp_c(i);
        if (t_c >= throttle_c) {
            // Reduce effective budget headroom on thermally throttling GPU
            b.total_vram_bytes = b.total_vram_bytes / 2;
            any_hot_gpu = true;
        }
        budgets.push_back(b);
    }

    const uint64_t other_vram = read_other_pids_vram_used();
    if (!budgets.empty() && other_vram > 0) {
        budgets[0].total_vram_bytes = (budgets[0].total_vram_bytes > other_vram)
            ? (budgets[0].total_vram_bytes - other_vram)
            : 0;
    }

    dstate->planner = std::make_unique<vkpool::PlacementPlanner>(
        std::move(budgets),
        any_hot_gpu ? VKPOOL_PLACE_LEAST_USED : VKPOOL_PLACE_SEQUENTIAL_WATERMARK,
        read_env_float("VKPOOL_WATERMARK", 0.90f),
        true,
        0
    );

    {
        const std::string pids_dir = resolve_vkpool_state_dir() + "/pids";
        ensure_dir_recursive(pids_dir);
        dstate->pid_telemetry_path = pids_dir + "/pid_" + std::to_string(static_cast<long long>(getpid())) + ".json";
        write_pid_telemetry(dstate.get(), true);
    }

    {
        std::lock_guard<std::mutex> lock(g_global_mutex);
        g_devices[dispatch_key(*pDevice)] = std::move(dstate);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks* pAllocator
) {
    if (!device) return;
    std::unique_ptr<DeviceState> dstate;
    {
        std::lock_guard<std::mutex> lock(g_global_mutex);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            dstate = std::move(it->second);
            g_devices.erase(it);
            g_device_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    if (!dstate) return;
    if (dstate->bypass) {
        if (dstate->next.DestroyDevice) {
            dstate->next.DestroyDevice(device, pAllocator);
        }
        return;
    }
    if (!dstate->pid_telemetry_path.empty()) {
        std::remove(dstate->pid_telemetry_path.c_str());
    }

    // Clean up cached mirrored pipelines & persistent shadows on secondary GPUs
    if (dstate->secondary_mgr) {
        for (auto& [k, mp] : dstate->mirrored_pipelines) {
            if (mp.exec_dev < dstate->secondary_mgr->device_count()) {
                VkDevice sdev = dstate->secondary_mgr->device(mp.exec_dev).device;
                if (mp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(sdev, mp.pipe, nullptr);
                if (mp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(sdev, mp.pl, nullptr);
                if (mp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(sdev, mp.dsl, nullptr);
                if (mp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(sdev, mp.sm, nullptr);
            }
        }
        dstate->mirrored_pipelines.clear();

        for (auto& [bk, brec] : dstate->buffers) {
            for (auto& [sidx, sh] : brec.shadows) {
                if (sidx < dstate->secondary_mgr->device_count()) {
                    VkDevice sdev = dstate->secondary_mgr->device(sidx).device;
                    if (sh.buffer != VK_NULL_HANDLE) vkDestroyBuffer(sdev, sh.buffer, nullptr);
                    if (sh.memory != VK_NULL_HANDLE && !sh.slab_owned) vkFreeMemory(sdev, sh.memory, nullptr);
                }
            }
            brec.shadows.clear();
        }
        for (auto& [sidx, slabs] : dstate->shadow_slabs) {
            if (sidx < dstate->secondary_mgr->device_count()) {
                VkDevice sdev = dstate->secondary_mgr->device(sidx).device;
                for (auto& slab : slabs) {
                    if (slab.memory != VK_NULL_HANDLE) vkFreeMemory(sdev, slab.memory, nullptr);
                }
            }
        }
        dstate->shadow_slabs.clear();
        for (size_t i = 0; i < dstate->secondary_exec_slots.size(); ++i) {
            if (i < dstate->secondary_mgr->device_count() && dstate->secondary_exec_slots[i]) {
                auto& sdev = dstate->secondary_mgr->device(static_cast<uint32_t>(i));
                auto& sl = *dstate->secondary_exec_slots[i];
                if (sdev.device != VK_NULL_HANDLE) {
                    if (sl.fence != VK_NULL_HANDLE) vkDestroyFence(sdev.device, sl.fence, nullptr);
                    if (sl.cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(sdev.device, sdev.compute_cmd_pool, 1, &sl.cmd);
                    if (sl.dpool != VK_NULL_HANDLE) vkDestroyDescriptorPool(sdev.device, sl.dpool, nullptr);
                    for (uint32_t r = 0; r < LayerExecSlot::kRingSize; ++r) {
                        if (sl.ring_pending[r] && sl.ring_fences[r] != VK_NULL_HANDLE) {
                            vkWaitForFences(sdev.device, 1, &sl.ring_fences[r], VK_TRUE, UINT64_MAX);
                            sl.ring_pending[r] = false;
                        }
                        if (sl.ring_fences[r] != VK_NULL_HANDLE) vkDestroyFence(sdev.device, sl.ring_fences[r], nullptr);
                        if (sl.ring_cmds[r] != VK_NULL_HANDLE) {
                            vkFreeCommandBuffers(sdev.device, sdev.compute_cmd_pool, 1, &sl.ring_cmds[r]);
                        }
                        if (sl.ring_dpools[r] != VK_NULL_HANDLE) {
                            vkDestroyDescriptorPool(sdev.device, sl.ring_dpools[r], nullptr);
                        }
                    }
                }
            }
        }
        dstate->secondary_exec_slots.clear();
    }

    if (dstate->primary_exec_slot.fence != VK_NULL_HANDLE && dstate->next.DestroyFence) {
        dstate->next.DestroyFence(device, dstate->primary_exec_slot.fence, nullptr);
    }
    if (dstate->primary_exec_slot.cmd != VK_NULL_HANDLE && dstate->primary_helper_pool != VK_NULL_HANDLE &&
        dstate->next.FreeCommandBuffers) {
        dstate->next.FreeCommandBuffers(device, dstate->primary_helper_pool, 1, &dstate->primary_exec_slot.cmd);
    }
    for (uint32_t s = 0; s < DeviceState::kPrimaryStageSlots; ++s) {
        if (dstate->primary_stage_fence[s] != VK_NULL_HANDLE && dstate->next.DestroyFence) {
            dstate->next.DestroyFence(device, dstate->primary_stage_fence[s], nullptr);
        }
        if (dstate->primary_stage_cmd[s] != VK_NULL_HANDLE && dstate->primary_helper_pool != VK_NULL_HANDLE &&
            dstate->next.FreeCommandBuffers) {
            dstate->next.FreeCommandBuffers(device, dstate->primary_helper_pool, 1, &dstate->primary_stage_cmd[s]);
        }
        if (dstate->primary_stage_mapped[s] && dstate->primary_stage_mem[s] != VK_NULL_HANDLE) {
            dstate->next.UnmapMemory(device, dstate->primary_stage_mem[s]);
        }
        if (dstate->primary_stage_buf[s] != VK_NULL_HANDLE) {
            dstate->next.DestroyBuffer(device, dstate->primary_stage_buf[s], nullptr);
        }
        if (dstate->primary_stage_mem[s] != VK_NULL_HANDLE) {
            dstate->next.FreeMemory(device, dstate->primary_stage_mem[s], nullptr);
        }
    }
    if (dstate->primary_helper_pool != VK_NULL_HANDLE && dstate->next.DestroyCommandPool) {
        dstate->next.DestroyCommandPool(device, dstate->primary_helper_pool, nullptr);
    }
    if (dstate->secondary_mgr || dstate->secondary_transfer) {
        g_deferred_shutdown.enqueue(std::move(dstate->secondary_transfer), std::move(dstate->secondary_mgr));
    }
    if (dstate->next.DestroyDevice) {
        dstate->next.DestroyDevice(device, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_AllocateMemory(
    VkDevice device,
    const VkMemoryAllocateInfo* pAllocateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDeviceMemory* pMemory
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pAllocateInfo || !pMemory) return VK_ERROR_INITIALIZATION_FAILED;
    g_deferred_shutdown.drain();

    const uint32_t mem_idx = pAllocateInfo->memoryTypeIndex;
    const VkMemoryPropertyFlags prop_flags =
        mem_idx < dstate->primary_mem_props.memoryTypeCount
            ? dstate->primary_mem_props.memoryTypes[mem_idx].propertyFlags
            : 0;
    const bool is_device_local = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    const bool is_host_visible = (prop_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool has_secondaries = dstate->member_count > 1;

    bool force_gpu0_bda = false;
    {
        const auto* ext = reinterpret_cast<const VkBaseInStructure*>(pAllocateInfo->pNext);
        while (ext) {
            if (ext->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
                const auto* flags_info = reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(ext);
                if (flags_info->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) {
                    force_gpu0_bda = true;
                    break;
                }
            }
            ext = ext->pNext;
        }
    }

    int32_t chosen = 0;
    int32_t reserved_dev = -2;
    const size_t alloc_sz = static_cast<size_t>(pAllocateInfo->allocationSize);
    if (is_device_local && dstate->planner && has_secondaries) {
        if (force_gpu0_bda) {
            chosen = 0;
            dstate->planner->reserve_device(0, alloc_sz);
            reserved_dev = 0;
        } else {
            chosen = dstate->planner->plan_and_reserve(alloc_sz, VKPOOL_HINT_AUTO);
            if (chosen >= -1) {
                reserved_dev = chosen;
            }
        }
    }

    auto release_reserved = [&]() {
        if (reserved_dev >= -1 && dstate->planner) {
            dstate->planner->release(reserved_dev, alloc_sz);
            reserved_dev = -2;
        }
    };

    auto try_host_overflow = [&]() -> VkResult {
        if (!is_device_local || read_env_u32("VKPOOL_HOST_OVERFLOW", 1) == 0) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        uint64_t safe_host_avail = 0;
        if (query_safe_host_ram_bytes(&safe_host_avail) &&
            pAllocateInfo->allocationSize > safe_host_avail) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        // Prefer true system RAM (HOST_VISIBLE | HOST_COHERENT WITHOUT DEVICE_LOCAL_BIT)
        // so we never hit the small 256 MiB ReBAR/BAR heap when spilling to host RAM.
        auto find_sysram_type = [&](VkMemoryPropertyFlags req_flags, bool require_non_device_local) -> uint32_t {
            uint32_t best = UINT32_MAX;
            VkDeviceSize best_heap = 0;
            for (uint32_t i = 0; i < dstate->primary_mem_props.memoryTypeCount; ++i) {
                const auto& mt = dstate->primary_mem_props.memoryTypes[i];
                if ((mt.propertyFlags & req_flags) != req_flags) continue;
                if (require_non_device_local && (mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    continue;
                }
                const VkDeviceSize heap_sz =
                    mt.heapIndex < dstate->primary_mem_props.memoryHeapCount
                        ? dstate->primary_mem_props.memoryHeaps[mt.heapIndex].size
                        : 0;
                if (best == UINT32_MAX || heap_sz > best_heap) {
                    best = i;
                    best_heap = heap_sz;
                }
            }
            return best;
        };
        uint32_t host_mtype = find_sysram_type(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            true
        );
        if (host_mtype == UINT32_MAX) {
            host_mtype = find_sysram_type(
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true
            );
        }
        if (host_mtype == UINT32_MAX) {
            host_mtype = find_sysram_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, true);
        }
        if (host_mtype == UINT32_MAX) {
            host_mtype = find_sysram_type(
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                false
            );
        }
        if (host_mtype == UINT32_MAX) {
            host_mtype = find_sysram_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
        }
        if (host_mtype == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;

        VkMemoryAllocateInfo host_ai = *pAllocateInfo;
        host_ai.memoryTypeIndex = host_mtype;
        VkResult hres = dstate->next.AllocateMemory(device, &host_ai, pAllocator, pMemory);
        if (hres == VK_SUCCESS) {
            if (dstate->planner && has_secondaries && reserved_dev != -1) {
                release_reserved();
                dstate->planner->reserve_device(-1, alloc_sz);
                reserved_dev = -1;
            }
            auto rec = std::make_unique<PooledMemoryRecord>();
            rec->owner_device = 0;
            rec->real_memory = *pMemory;
            rec->size = pAllocateInfo->allocationSize;
            rec->memory_type_index = host_mtype;
            rec->is_device_local = false;
            rec->is_host_visible = true;
            rec->is_host_overflow = true;
            rec->planner_device = reserved_dev;
            std::unique_lock<std::shared_mutex> lock(dstate->mu);
            dstate->memories[reinterpret_cast<uint64_t>(*pMemory)] = std::move(rec);
        }
        return hres;
    };

    if (chosen == -1) {
        VkResult hres = try_host_overflow();
        if (hres == VK_SUCCESS) return VK_SUCCESS;
        release_reserved();
        chosen = 0;
    } else if (chosen < 0) {
        chosen = 0;
    }

    if (chosen > 0 && !ensure_secondary_mgr(dstate)) {
        release_reserved();
        chosen = 0;
    }

    if (!is_device_local && is_host_visible &&
        pAllocateInfo->allocationSize >= 64ULL * 1024ULL * 1024ULL &&
        read_env_u32("VKPOOL_HOST_GUARD", 1) != 0) {
        uint64_t safe_host_avail = 0;
        if (query_safe_host_ram_bytes(&safe_host_avail) &&
            pAllocateInfo->allocationSize > safe_host_avail) {
            release_reserved();
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }

    if (chosen == 0) {
        VkMemoryAllocateInfo prio_ai = *pAllocateInfo;
        VkMemoryPriorityAllocateInfoEXT prio_ext{};
        prio_ext.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
        prio_ext.pNext = const_cast<void*>(pAllocateInfo->pNext);
        prio_ext.priority = (pAllocateInfo->allocationSize >= 4ULL * 1024ULL * 1024ULL) ? 1.0f : 0.5f;
        const VkMemoryAllocateInfo* use_ai = pAllocateInfo;
        if (is_device_local && dstate->primary_has_memory_priority &&
            read_env_u32("VKPOOL_MEMORY_PRIORITY", 1) != 0) {
            prio_ai.pNext = &prio_ext;
            use_ai = &prio_ai;
        }
        VkResult res = dstate->next.AllocateMemory(device, use_ai, pAllocator, pMemory);
        if (res != VK_SUCCESS && is_device_local && !force_gpu0_bda && has_secondaries && ensure_secondary_mgr(dstate)) {
            release_reserved();
            chosen = 1;
        } else {
            if (res == VK_SUCCESS) {
                if (is_device_local && dstate->planner && has_secondaries && reserved_dev != 0) {
                    release_reserved();
                    dstate->planner->reserve_device(0, alloc_sz);
                    reserved_dev = 0;
                }
                auto rec = std::make_unique<PooledMemoryRecord>();
                rec->owner_device = 0;
                rec->real_memory = *pMemory;
                rec->size = pAllocateInfo->allocationSize;
                rec->memory_type_index = mem_idx;
                rec->is_device_local = is_device_local;
                rec->is_host_visible = is_host_visible;
                rec->planner_device = reserved_dev;
                std::unique_lock<std::shared_mutex> lock(dstate->mu);
                dstate->memories[reinterpret_cast<uint64_t>(*pMemory)] = std::move(rec);
            } else {
                release_reserved();
                VkResult hres = try_host_overflow();
                if (hres == VK_SUCCESS) return VK_SUCCESS;
            }
            return res;
        }
    }

    VkDeviceMemory real_mem = VK_NULL_HANDLE;
    uint32_t actual_sec = static_cast<uint32_t>(chosen);
    VkMemoryAllocateInfo sec_ai = *pAllocateInfo;
    VkResult sec_res = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    {
        std::vector<uint32_t> candidates;
        candidates.push_back(static_cast<uint32_t>(chosen));
        for (uint32_t s = 1; s < dstate->member_count; ++s) {
            if (s != static_cast<uint32_t>(chosen)) candidates.push_back(s);
        }
        for (uint32_t cand : candidates) {
            auto& sec = dstate->secondary_mgr->device(cand);
            sec_ai = *pAllocateInfo;
            if (sec.device_local_mem_type != UINT32_MAX) {
                sec_ai.memoryTypeIndex = sec.device_local_mem_type;
            }
            sec_res = vkAllocateMemory(sec.device, &sec_ai, nullptr, &real_mem);
            if (sec_res == VK_SUCCESS) {
                actual_sec = cand;
                break;
            }
        }
    }
    if (sec_res != VK_SUCCESS) {
        release_reserved();
        VkResult hres = try_host_overflow();
        if (hres == VK_SUCCESS) return VK_SUCCESS;
        return sec_res;
    }
    chosen = static_cast<int32_t>(actual_sec);
    if (dstate->planner && has_secondaries && reserved_dev != chosen) {
        release_reserved();
        dstate->planner->reserve_device(chosen, alloc_sz);
        reserved_dev = chosen;
    }

    auto rec = std::make_unique<PooledMemoryRecord>();
    rec->owner_device = static_cast<uint32_t>(chosen);
    rec->real_memory = real_mem;
    rec->size = pAllocateInfo->allocationSize;
    rec->memory_type_index = sec_ai.memoryTypeIndex;
    rec->is_device_local = true;
    rec->is_host_visible = false;
    rec->planner_device = reserved_dev;

    auto* raw_ptr = rec.get();
    VkDeviceMemory synth_handle = reinterpret_cast<VkDeviceMemory>(raw_ptr);
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->memories[reinterpret_cast<uint64_t>(synth_handle)] = std::move(rec);
    }
    dstate->has_secondary_allocs.store(true, std::memory_order_release);
    *pMemory = synth_handle;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkpool_FreeMemory(
    VkDevice device,
    VkDeviceMemory memory,
    const VkAllocationCallbacks* pAllocator
) {
    if (memory == VK_NULL_HANDLE) return;
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;

    std::unique_ptr<PooledMemoryRecord> rec;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->memories.find(reinterpret_cast<uint64_t>(memory));
        if (it != dstate->memories.end()) {
            rec = std::move(it->second);
            dstate->memories.erase(it);
        }
    }

    if (!rec || rec->owner_device == 0) {
        dstate->next.FreeMemory(device, rec ? rec->real_memory : memory, pAllocator);
        if (rec && dstate->planner && rec->planner_device >= -1) {
            dstate->planner->release(rec->planner_device, static_cast<size_t>(rec->size));
        }
        return;
    }

    auto& sec = dstate->secondary_mgr->device(rec->owner_device);
    vkFreeMemory(sec.device, rec->real_memory, nullptr);
    if (dstate->planner && rec->planner_device >= -1) {
        dstate->planner->release(rec->planner_device, static_cast<size_t>(rec->size));
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_MapMemory(
    VkDevice device,
    VkDeviceMemory memory,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkMemoryMapFlags flags,
    void** ppData
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;

    uint32_t owner = 0;
    VkDeviceMemory real_mem = memory;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->memories.find(reinterpret_cast<uint64_t>(memory));
        if (it != dstate->memories.end()) {
            owner = it->second->owner_device;
            real_mem = it->second->real_memory;
        }
    }

    if (owner == 0) {
        return dstate->next.MapMemory(device, real_mem, offset, size, flags, ppData);
    }
    flush_secondary_device_slot(dstate, owner);
    auto& sec = dstate->secondary_mgr->device(owner);
    return vkMapMemory(sec.device, real_mem, offset, size, flags, ppData);
}

VKAPI_ATTR void VKAPI_CALL vkpool_UnmapMemory(VkDevice device, VkDeviceMemory memory) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;

    uint32_t owner = 0;
    VkDeviceMemory real_mem = memory;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->memories.find(reinterpret_cast<uint64_t>(memory));
        if (it != dstate->memories.end()) {
            owner = it->second->owner_device;
            real_mem = it->second->real_memory;
        }
    }

    if (owner == 0) {
        dstate->next.UnmapMemory(device, real_mem);
        return;
    }
    auto& sec = dstate->secondary_mgr->device(owner);
    vkUnmapMemory(sec.device, real_mem);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_FlushMappedMemoryRanges(
    VkDevice device,
    uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.FlushMappedMemoryRanges) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pMemoryRanges || memoryRangeCount == 0) return VK_SUCCESS;
    std::vector<VkMappedMemoryRange> unwrapped;
    unwrapped.reserve(memoryRangeCount);
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t i = 0; i < memoryRangeCount; ++i) {
            VkMappedMemoryRange r = pMemoryRanges[i];
            auto it = dstate->memories.find(reinterpret_cast<uint64_t>(r.memory));
            if (it != dstate->memories.end()) {
                if (it->second->owner_device != 0) continue;
                r.memory = it->second->real_memory;
            }
            unwrapped.push_back(r);
        }
    }
    if (unwrapped.empty()) return VK_SUCCESS;
    return dstate->next.FlushMappedMemoryRanges(
        device, static_cast<uint32_t>(unwrapped.size()), unwrapped.data()
    );
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_InvalidateMappedMemoryRanges(
    VkDevice device,
    uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.InvalidateMappedMemoryRanges) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pMemoryRanges || memoryRangeCount == 0) return VK_SUCCESS;
    std::vector<VkMappedMemoryRange> unwrapped;
    unwrapped.reserve(memoryRangeCount);
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t i = 0; i < memoryRangeCount; ++i) {
            VkMappedMemoryRange r = pMemoryRanges[i];
            auto it = dstate->memories.find(reinterpret_cast<uint64_t>(r.memory));
            if (it != dstate->memories.end()) {
                if (it->second->owner_device != 0) continue;
                r.memory = it->second->real_memory;
            }
            unwrapped.push_back(r);
        }
    }
    if (unwrapped.empty()) return VK_SUCCESS;
    return dstate->next.InvalidateMappedMemoryRanges(
        device, static_cast<uint32_t>(unwrapped.size()), unwrapped.data()
    );
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateBuffer(
    VkDevice device,
    const VkBufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkBuffer* pBuffer
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;

    VkBufferCreateInfo patched = *pCreateInfo;
    patched.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VkResult res = dstate->next.CreateBuffer(device, &patched, pAllocator, pBuffer);
    if (res == VK_SUCCESS) {
        PooledBufferRecord brec{};
        brec.create_info = patched;
        brec.create_info.pNext = nullptr;
        brec.create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        brec.create_info.queueFamilyIndexCount = 0;
        brec.create_info.pQueueFamilyIndices = nullptr;
        brec.owner_device = 0;
        brec.latest_valid_device = 0;
        brec.real_buffer = *pBuffer;
        brec.uses_bda = (pCreateInfo->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->buffers[reinterpret_cast<uint64_t>(*pBuffer)] = std::move(brec);
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_BindBufferMemory(
    VkDevice device,
    VkBuffer buffer,
    VkDeviceMemory memory,
    VkDeviceSize memoryOffset
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;

    uint32_t mem_owner = 0;
    VkDeviceMemory real_mem = memory;
    bool is_host_vis = false;
    bool is_host_ovf = false;
    VkBufferCreateInfo bci{};
    bool found_buf = false;

    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto mit = dstate->memories.find(reinterpret_cast<uint64_t>(memory));
        if (mit != dstate->memories.end()) {
            mem_owner = mit->second->owner_device;
            real_mem = mit->second->real_memory;
            is_host_vis = mit->second->is_host_visible;
            is_host_ovf = mit->second->is_host_overflow;
        }
        auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(buffer));
        if (bit != dstate->buffers.end()) {
            bci = bit->second.create_info;
            found_buf = true;
        }
    }

    if (mem_owner == 0) {
        VkResult res = dstate->next.BindBufferMemory(device, buffer, real_mem, memoryOffset);
        if (res == VK_SUCCESS) {
            std::unique_lock<std::shared_mutex> lock(dstate->mu);
            auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(buffer));
            if (bit != dstate->buffers.end()) {
                bit->second.bound_memory = real_mem;
                bit->second.bound_offset = memoryOffset;
                bit->second.is_host_visible = is_host_vis;
                bit->second.is_host_overflow = is_host_ovf;
                bit->second.latest_valid_device = 0;
                bit->second.bound = true;
            }
        }
        return res;
    }

    if (!found_buf) return VK_ERROR_UNKNOWN;
    auto& sec = dstate->secondary_mgr->device(mem_owner);
    VkBuffer sec_buf = VK_NULL_HANDLE;
    VkResult res = vkCreateBuffer(sec.device, &bci, nullptr, &sec_buf);
    if (res != VK_SUCCESS) return res;

    res = vkBindBufferMemory(sec.device, sec_buf, real_mem, memoryOffset);
    if (res != VK_SUCCESS) {
        vkDestroyBuffer(sec.device, sec_buf, nullptr);
        return res;
    }

    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(buffer));
        if (bit != dstate->buffers.end()) {
            bit->second.owner_device = mem_owner;
            bit->second.latest_valid_device = mem_owner;
            bit->second.real_buffer = sec_buf;
            bit->second.bound_memory = real_mem;
            bit->second.bound_offset = memoryOffset;
            bit->second.bound = true;
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_BindBufferMemory2(
    VkDevice device,
    uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos
) {
    if (!pBindInfos) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        VkResult r = vkpool_BindBufferMemory(
            device, pBindInfos[i].buffer, pBindInfos[i].memory, pBindInfos[i].memoryOffset
        );
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetBufferMemoryRequirements2(
    VkDevice device,
    const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pInfo || !pMemoryRequirements) return;
    if (dstate->next.GetBufferMemoryRequirements2) {
        dstate->next.GetBufferMemoryRequirements2(device, pInfo, pMemoryRequirements);
    } else if (dstate->next.GetBufferMemoryRequirements) {
        dstate->next.GetBufferMemoryRequirements(device, pInfo->buffer, &pMemoryRequirements->memoryRequirements);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_GetDeviceQueue2(
    VkDevice device,
    const VkDeviceQueueInfo2* pQueueInfo,
    VkQueue* pQueue
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pQueueInfo || !pQueue) return;
    if (dstate->next.GetDeviceQueue2) {
        dstate->next.GetDeviceQueue2(device, pQueueInfo, pQueue);
    } else if (dstate->next.GetDeviceQueue) {
        dstate->next.GetDeviceQueue(device, pQueueInfo->queueFamilyIndex, pQueueInfo->queueIndex, pQueue);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyBuffer(
    VkDevice device,
    VkBuffer buffer,
    const VkAllocationCallbacks* pAllocator
) {
    if (buffer == VK_NULL_HANDLE) return;
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;

    PooledBufferRecord brec{};
    bool found = false;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(buffer));
        if (it != dstate->buffers.end()) {
            brec = std::move(it->second);
            dstate->buffers.erase(it);
            found = true;
        }
    }

    if (found && dstate->secondary_mgr) {
        for (auto& [sidx, sh] : brec.shadows) {
            if (sidx < dstate->secondary_mgr->device_count()) {
                VkDevice sdev = dstate->secondary_mgr->device(sidx).device;
                if (sh.buffer != VK_NULL_HANDLE) vkDestroyBuffer(sdev, sh.buffer, nullptr);
                if (sh.memory != VK_NULL_HANDLE && !sh.slab_owned) vkFreeMemory(sdev, sh.memory, nullptr);
            }
        }
        if (brec.owner_device > 0 && brec.real_buffer != VK_NULL_HANDLE) {
            auto& sec = dstate->secondary_mgr->device(brec.owner_device);
            vkDestroyBuffer(sec.device, brec.real_buffer, nullptr);
        }
    }
    dstate->next.DestroyBuffer(device, buffer, pAllocator);
}

// ---------------------------------------------------------------------------
// Shader, Pipeline, Descriptor & Command Buffer Interception
// ---------------------------------------------------------------------------

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateShaderModule(
    VkDevice device,
    const VkShaderModuleCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkShaderModule* pShaderModule
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
    if (res == VK_SUCCESS && pCreateInfo && pCreateInfo->pCode && pCreateInfo->codeSize > 0) {
        ShaderModuleRecord rec{};
        rec.spirv.assign(pCreateInfo->pCode, pCreateInfo->pCode + (pCreateInfo->codeSize / sizeof(uint32_t)));
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->shaders[reinterpret_cast<uint64_t>(*pShaderModule)] = std::move(rec);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyShaderModule(
    VkDevice device,
    VkShaderModule shaderModule,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->shaders.erase(reinterpret_cast<uint64_t>(shaderModule));
    }
    dstate->next.DestroyShaderModule(device, shaderModule, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateDescriptorSetLayout(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorSetLayout* pSetLayout
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreateDescriptorSetLayout(device, pCreateInfo, pAllocator, pSetLayout);
    if (res == VK_SUCCESS && pCreateInfo) {
        DescriptorSetLayoutRecord rec{};
        if (pCreateInfo->pBindings && pCreateInfo->bindingCount > 0) {
            rec.bindings.assign(pCreateInfo->pBindings, pCreateInfo->pBindings + pCreateInfo->bindingCount);
        }
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->ds_layouts[reinterpret_cast<uint64_t>(*pSetLayout)] = std::move(rec);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyDescriptorSetLayout(
    VkDevice device,
    VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->ds_layouts.erase(reinterpret_cast<uint64_t>(descriptorSetLayout));
    }
    dstate->next.DestroyDescriptorSetLayout(device, descriptorSetLayout, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreatePipelineLayout(
    VkDevice device,
    const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPipelineLayout* pPipelineLayout
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreatePipelineLayout(device, pCreateInfo, pAllocator, pPipelineLayout);
    if (res == VK_SUCCESS && pCreateInfo) {
        PipelineLayoutRecord rec{};
        if (pCreateInfo->pSetLayouts && pCreateInfo->setLayoutCount > 0) {
            rec.set_layouts.assign(pCreateInfo->pSetLayouts, pCreateInfo->pSetLayouts + pCreateInfo->setLayoutCount);
        }
        if (pCreateInfo->pPushConstantRanges && pCreateInfo->pushConstantRangeCount > 0) {
            rec.push_ranges.assign(
                pCreateInfo->pPushConstantRanges,
                pCreateInfo->pPushConstantRanges + pCreateInfo->pushConstantRangeCount
            );
        }
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->pipe_layouts[reinterpret_cast<uint64_t>(*pPipelineLayout)] = std::move(rec);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyPipelineLayout(
    VkDevice device,
    VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->pipe_layouts.erase(reinterpret_cast<uint64_t>(pipelineLayout));
    }
    dstate->next.DestroyPipelineLayout(device, pipelineLayout, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateComputePipelines(
    VkDevice device,
    VkPipelineCache pipelineCache,
    uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator,
    VkPipeline* pPipelines
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreateComputePipelines(
        device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines
    );
    if (res == VK_SUCCESS && pCreateInfos && pPipelines) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t i = 0; i < createInfoCount; ++i) {
            ComputePipelineRecord rec{};
            rec.shader_module = pCreateInfos[i].stage.module;
            rec.entry_point = pCreateInfos[i].stage.pName ? pCreateInfos[i].stage.pName : "main";
            rec.layout = pCreateInfos[i].layout;
            rec.stage_flags = pCreateInfos[i].stage.flags;
            {
                const auto* sext = reinterpret_cast<const VkBaseInStructure*>(pCreateInfos[i].stage.pNext);
                while (sext) {
                    if (sext->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                        const auto* rsg = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(sext);
                        rec.has_req_subgroup_size = true;
                        rec.required_subgroup_size = rsg->requiredSubgroupSize;
                        break;
                    }
                    sext = sext->pNext;
                }
            }
            if (const auto* si = pCreateInfos[i].stage.pSpecializationInfo) {
                if (si->pMapEntries && si->mapEntryCount > 0) {
                    rec.spec_entries.assign(si->pMapEntries, si->pMapEntries + si->mapEntryCount);
                }
                if (si->pData && si->dataSize > 0) {
                    const auto* bytes = static_cast<const uint8_t*>(si->pData);
                    rec.spec_data.assign(bytes, bytes + si->dataSize);
                }
            }
            dstate->pipelines[reinterpret_cast<uint64_t>(pPipelines[i])] = std::move(rec);
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyPipeline(
    VkDevice device,
    VkPipeline pipeline,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;

    std::vector<MirroredPipeline> to_destroy;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->pipelines.erase(reinterpret_cast<uint64_t>(pipeline));
        for (uint32_t d = 1; d < dstate->member_count; ++d) {
            const uint64_t k = reinterpret_cast<uint64_t>(pipeline) ^ (static_cast<uint64_t>(d) << 56);
            auto it = dstate->mirrored_pipelines.find(k);
            if (it != dstate->mirrored_pipelines.end()) {
                to_destroy.push_back(it->second);
                dstate->mirrored_pipelines.erase(it);
            }
        }
    }
    if (dstate->secondary_mgr) {
        for (auto& mp : to_destroy) {
            if (mp.exec_dev < dstate->secondary_mgr->device_count()) {
                VkDevice sdev = dstate->secondary_mgr->device(mp.exec_dev).device;
                if (mp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(sdev, mp.pipe, nullptr);
                if (mp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(sdev, mp.pl, nullptr);
                if (mp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(sdev, mp.dsl, nullptr);
                if (mp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(sdev, mp.sm, nullptr);
            }
        }
    }
    dstate->next.DestroyPipeline(device, pipeline, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_AllocateDescriptorSets(
    VkDevice device,
    const VkDescriptorSetAllocateInfo* pAllocateInfo,
    VkDescriptorSet* pDescriptorSets
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.AllocateDescriptorSets(device, pAllocateInfo, pDescriptorSets);
    if (res == VK_SUCCESS && pAllocateInfo && pDescriptorSets) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; ++i) {
            DescriptorSetRecord rec{};
            rec.layout = pAllocateInfo->pSetLayouts ? pAllocateInfo->pSetLayouts[i] : VK_NULL_HANDLE;
            dstate->desc_sets[reinterpret_cast<uint64_t>(pDescriptorSets[i])] = std::move(rec);
        }
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_UpdateDescriptorSets(
    VkDevice device,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites,
    uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet* pDescriptorCopies
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;

    std::vector<VkWriteDescriptorSet> primary_writes;
    primary_writes.reserve(descriptorWriteCount);

    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            const auto& w = pDescriptorWrites[i];
            bool touches_secondary = false;
            if (w.pBufferInfo &&
                (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                 w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)) {
                auto& ds = dstate->desc_sets[reinterpret_cast<uint64_t>(w.dstSet)];
                DescriptorBindingInfo info{};
                info.buffer = w.pBufferInfo[0].buffer;
                info.offset = w.pBufferInfo[0].offset;
                info.range = w.pBufferInfo[0].range;
                info.type = w.descriptorType;
                ds.bindings[w.dstBinding] = info;

                auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(info.buffer));
                if (bit != dstate->buffers.end() && bit->second.owner_device > 0) {
                    touches_secondary = true;
                }
            } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                       w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                dstate->desc_sets[reinterpret_cast<uint64_t>(w.dstSet)].has_image_binding = true;
            }
            if (!touches_secondary) {
                primary_writes.push_back(w);
            }
        }
    }

    if (!primary_writes.empty() || descriptorCopyCount > 0) {
        dstate->next.UpdateDescriptorSets(
            device,
            static_cast<uint32_t>(primary_writes.size()),
            primary_writes.empty() ? nullptr : primary_writes.data(),
            descriptorCopyCount,
            pDescriptorCopies
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites
);

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateDescriptorUpdateTemplate(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.CreateDescriptorUpdateTemplate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreateDescriptorUpdateTemplate(
        device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate
    );
    if (res == VK_SUCCESS && pCreateInfo && pDescriptorUpdateTemplate) {
        DescriptorUpdateTemplateRecord rec{};
        if (pCreateInfo->pDescriptorUpdateEntries && pCreateInfo->descriptorUpdateEntryCount > 0) {
            rec.entries.assign(
                pCreateInfo->pDescriptorUpdateEntries,
                pCreateInfo->pDescriptorUpdateEntries + pCreateInfo->descriptorUpdateEntryCount
            );
        }
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->desc_templates[reinterpret_cast<uint64_t>(*pDescriptorUpdateTemplate)] = std::move(rec);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyDescriptorUpdateTemplate(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    if (descriptorUpdateTemplate != VK_NULL_HANDLE) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->desc_templates.erase(reinterpret_cast<uint64_t>(descriptorUpdateTemplate));
    }
    if (dstate->next.DestroyDescriptorUpdateTemplate) {
        dstate->next.DestroyDescriptorUpdateTemplate(device, descriptorUpdateTemplate, pAllocator);
    }
}

static void expand_template_writes(
    DeviceState* dstate,
    VkDescriptorSet dst_set,
    VkDescriptorUpdateTemplate tmpl,
    const void* pData,
    std::vector<VkDescriptorBufferInfo>& out_dbis,
    std::vector<VkWriteDescriptorSet>& out_writes
) {
    if (!pData) return;
    DescriptorUpdateTemplateRecord rec{};
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->desc_templates.find(reinterpret_cast<uint64_t>(tmpl));
        if (it == dstate->desc_templates.end()) return;
        rec = it->second;
    }
    size_t total_descriptors = 0;
    for (const auto& e : rec.entries) {
        if (e.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
            e.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            total_descriptors += e.descriptorCount;
        }
    }
    out_dbis.reserve(out_dbis.size() + total_descriptors);
    out_writes.reserve(out_writes.size() + total_descriptors);

    const auto* base = static_cast<const uint8_t*>(pData);
    for (const auto& e : rec.entries) {
        if (e.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
            e.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            continue;
        }
        for (uint32_t j = 0; j < e.descriptorCount; ++j) {
            const auto* dbi = reinterpret_cast<const VkDescriptorBufferInfo*>(
                base + e.offset + static_cast<size_t>(j) * e.stride
            );
            out_dbis.push_back(*dbi);
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dst_set;
            w.dstBinding = e.dstBinding;
            w.dstArrayElement = e.dstArrayElement + j;
            w.descriptorCount = 1;
            w.descriptorType = e.descriptorType;
            w.pBufferInfo = &out_dbis.back();
            out_writes.push_back(w);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_UpdateDescriptorSetWithTemplate(
    VkDevice device,
    VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const void* pData
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    std::vector<VkDescriptorBufferInfo> dbis;
    std::vector<VkWriteDescriptorSet> writes;
    expand_template_writes(dstate, descriptorSet, descriptorUpdateTemplate, pData, dbis, writes);
    if (!writes.empty()) {
        vkpool_UpdateDescriptorSets(
            device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr
        );
    } else if (dstate->next.UpdateDescriptorSetWithTemplate) {
        dstate->next.UpdateDescriptorSetWithTemplate(device, descriptorSet, descriptorUpdateTemplate, pData);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer commandBuffer,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout,
    uint32_t set,
    const void* pData
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    std::vector<VkDescriptorBufferInfo> dbis;
    std::vector<VkWriteDescriptorSet> writes;
    expand_template_writes(dstate, VK_NULL_HANDLE, descriptorUpdateTemplate, pData, dbis, writes);
    if (!writes.empty()) {
        vkpool_CmdPushDescriptorSetKHR(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, layout, set,
            static_cast<uint32_t>(writes.size()), writes.data()
        );
    } else if (dstate->next.CmdPushDescriptorSetWithTemplateKHR) {
        dstate->next.CmdPushDescriptorSetWithTemplateKHR(
            commandBuffer, descriptorUpdateTemplate, layout, set, pData
        );
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_AllocateCommandBuffers(
    VkDevice device,
    const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.AllocateCommandBuffers) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.AllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
    if (res == VK_SUCCESS && pAllocateInfo && pCommandBuffers) {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto& vec = dstate->cmd_pool_cbs[reinterpret_cast<uint64_t>(pAllocateInfo->commandPool)];
        for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
            vec.push_back(pCommandBuffers[i]);
        }
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_ResetCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    VkCommandPoolResetFlags flags
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.ResetCommandPool) return VK_ERROR_INITIALIZATION_FAILED;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto it = dstate->cmd_pool_cbs.find(reinterpret_cast<uint64_t>(commandPool));
        if (it != dstate->cmd_pool_cbs.end()) {
            for (VkCommandBuffer cb : it->second) {
                dstate->cmd_buffers.erase(cb);
            }
        }
    }
    return dstate->next.ResetCommandPool(device, commandPool, flags);
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroyCommandPool(
    VkDevice device,
    VkCommandPool commandPool,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    if (commandPool != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto it = dstate->cmd_pool_cbs.find(reinterpret_cast<uint64_t>(commandPool));
        if (it != dstate->cmd_pool_cbs.end()) {
            for (VkCommandBuffer cb : it->second) {
                dstate->cmd_buffers.erase(cb);
            }
            dstate->cmd_pool_cbs.erase(it);
        }
    }
    if (dstate->next.DestroyCommandPool) {
        dstate->next.DestroyCommandPool(device, commandPool, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_BeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo* pBeginInfo
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    if (dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        cb = CommandBufferState{};
        cb.ops.reserve(64);
    }
    return dstate->next.BeginCommandBuffer(commandBuffer, pBeginInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_ResetCommandBuffer(
    VkCommandBuffer commandBuffer,
    VkCommandBufferResetFlags flags
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    if (dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        dstate->cmd_buffers.erase(commandBuffer);
    }
    return dstate->next.ResetCommandBuffer(commandBuffer, flags);
}

VKAPI_ATTR void VKAPI_CALL vkpool_FreeCommandBuffers(
    VkDevice device,
    VkCommandPool commandPool,
    uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto pit = dstate->cmd_pool_cbs.find(reinterpret_cast<uint64_t>(commandPool));
        for (uint32_t i = 0; i < commandBufferCount; ++i) {
            dstate->cmd_buffers.erase(pCommandBuffers[i]);
            if (pit != dstate->cmd_pool_cbs.end()) {
                auto& vec = pit->second;
                vec.erase(std::remove(vec.begin(), vec.end(), pCommandBuffers[i]), vec.end());
            }
        }
    }
    dstate->next.FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t set,
    uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdPushDescriptorSetKHR) {
            dstate->next.CmdPushDescriptorSetKHR(
                commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites
            );
        }
        return;
    }
    bool touches_secondary = false;
    std::vector<std::pair<uint32_t, DescriptorBindingInfo>> updates;
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE && pDescriptorWrites) {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
            const auto& w = pDescriptorWrites[i];
            if (w.pBufferInfo &&
                (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                 w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)) {
                DescriptorBindingInfo info{};
                info.buffer = w.pBufferInfo[0].buffer;
                info.offset = w.pBufferInfo[0].offset;
                info.range = w.pBufferInfo[0].range;
                info.type = w.descriptorType;
                updates.emplace_back(w.dstBinding, info);

                auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(info.buffer));
                if (bit != dstate->buffers.end() &&
                    (bit->second.owner_device > 0 || bit->second.latest_valid_device > 0)) {
                    touches_secondary = true;
                }
            }
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
            cb.bound_layout = layout;
            for (const auto& [bidx, binfo] : updates) {
                cb.pushed_bindings[bidx] = binfo;
            }
            if (touches_secondary) cb.has_cross_gpu_ops = true;
        }
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdPushDescriptorSetKHR) {
        dstate->next.CmdPushDescriptorSetKHR(
            commandBuffer, pipelineBindPoint, layout, set, descriptorWriteCount, pDescriptorWrites
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdBindPipeline(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        dstate->next.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
            cb.bound_pipeline = pipeline;
        }
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) dstate->next.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t descriptorSetCount,
    const VkDescriptorSet* pDescriptorSets,
    uint32_t dynamicOffsetCount,
    const uint32_t* pDynamicOffsets
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        dstate->next.CmdBindDescriptorSets(
            commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount,
            pDescriptorSets, dynamicOffsetCount, pDynamicOffsets
        );
        return;
    }

    bool touches_secondary = false;
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        for (uint32_t i = 0; i < descriptorSetCount; ++i) {
            auto dsit = dstate->desc_sets.find(reinterpret_cast<uint64_t>(pDescriptorSets[i]));
            if (dsit != dstate->desc_sets.end()) {
                for (const auto& [bidx, binfo] : dsit->second.bindings) {
                    auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(binfo.buffer));
                    if (bit != dstate->buffers.end() &&
                        (bit->second.owner_device > 0 || bit->second.latest_valid_device > 0)) {
                        touches_secondary = true;
                        break;
                    }
                }
            }
            if (touches_secondary) break;
        }
    }

    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
            cb.bound_layout = layout;
            if (cb.bound_sets.size() < firstSet + descriptorSetCount) {
                cb.bound_sets.resize(firstSet + descriptorSetCount, VK_NULL_HANDLE);
            }
            for (uint32_t i = 0; i < descriptorSetCount; ++i) {
                cb.bound_sets[firstSet + i] = pDescriptorSets[i];
            }
            if (touches_secondary) cb.has_cross_gpu_ops = true;
        }
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) {
        dstate->next.CmdBindDescriptorSets(
            commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount,
            pDescriptorSets, dynamicOffsetCount, pDynamicOffsets
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPushConstants(
    VkCommandBuffer commandBuffer,
    VkPipelineLayout layout,
    VkShaderStageFlags stageFlags,
    uint32_t offset,
    uint32_t size,
    const void* pValues
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        dstate->next.CmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues);
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (cb.push_constants.size() < offset + size) {
            cb.push_constants.resize(offset + size, 0);
        }
        if (pValues && size > 0) {
            std::memcpy(cb.push_constants.data() + offset, pValues, size);
        }
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) {
        dstate->next.CmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdCopyBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferCopy* pRegions
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto sit = dstate->buffers.find(reinterpret_cast<uint64_t>(srcBuffer));
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(dstBuffer));
        const uint32_t sdev = (sit != dstate->buffers.end())
            ? std::max(sit->second.owner_device, sit->second.latest_valid_device)
            : 0u;
        const uint32_t ddev = (dit != dstate->buffers.end())
            ? std::max(dit->second.owner_device, dit->second.latest_valid_device)
            : 0u;
        touches_secondary = (sdev > 0 || ddev > 0);
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::CopyBuffer;
        op.src_buffer = srcBuffer;
        op.dst_buffer = dstBuffer;
        if (pRegions && regionCount > 0) {
            op.regions.assign(pRegions, pRegions + regionCount);
        }
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) {
        dstate->next.CmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdCopyBufferToImage(
    VkCommandBuffer commandBuffer,
    VkBuffer srcBuffer,
    VkImage dstImage,
    VkImageLayout dstImageLayout,
    uint32_t regionCount,
    const VkBufferImageCopy* pRegions
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto sit = dstate->buffers.find(reinterpret_cast<uint64_t>(srcBuffer));
        if (sit != dstate->buffers.end() &&
            (sit->second.owner_device > 0 || sit->second.latest_valid_device > 0)) {
            touches_secondary = true;
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::CopyBufferToImage;
        op.src_buffer = srcBuffer;
        op.image = dstImage;
        op.image_layout = dstImageLayout;
        if (pRegions && regionCount > 0) {
            op.img_regions.assign(pRegions, pRegions + regionCount);
        }
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdCopyBufferToImage) {
        dstate->next.CmdCopyBufferToImage(
            commandBuffer, srcBuffer, dstImage, dstImageLayout, regionCount, pRegions
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdCopyImageToBuffer(
    VkCommandBuffer commandBuffer,
    VkImage srcImage,
    VkImageLayout srcImageLayout,
    VkBuffer dstBuffer,
    uint32_t regionCount,
    const VkBufferImageCopy* pRegions
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(dstBuffer));
        if (dit != dstate->buffers.end() &&
            (dit->second.owner_device > 0 || dit->second.latest_valid_device > 0)) {
            touches_secondary = true;
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::CopyImageToBuffer;
        op.dst_buffer = dstBuffer;
        op.image = srcImage;
        op.image_layout = srcImageLayout;
        if (pRegions && regionCount > 0) {
            op.img_regions.assign(pRegions, pRegions + regionCount);
        }
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdCopyImageToBuffer) {
        dstate->next.CmdCopyImageToBuffer(
            commandBuffer, srcImage, srcImageLayout, dstBuffer, regionCount, pRegions
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdCopyBuffer2(
    VkCommandBuffer commandBuffer,
    const VkCopyBufferInfo2* pCopyBufferInfo
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate || !pCopyBufferInfo) return;
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto sit = dstate->buffers.find(reinterpret_cast<uint64_t>(pCopyBufferInfo->srcBuffer));
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(pCopyBufferInfo->dstBuffer));
        const uint32_t sdev = (sit != dstate->buffers.end())
            ? std::max(sit->second.owner_device, sit->second.latest_valid_device)
            : 0u;
        const uint32_t ddev = (dit != dstate->buffers.end())
            ? std::max(dit->second.owner_device, dit->second.latest_valid_device)
            : 0u;
        touches_secondary = (sdev > 0 || ddev > 0);
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::CopyBuffer;
        op.src_buffer = pCopyBufferInfo->srcBuffer;
        op.dst_buffer = pCopyBufferInfo->dstBuffer;
        if (pCopyBufferInfo->pRegions && pCopyBufferInfo->regionCount > 0) {
            op.regions.reserve(pCopyBufferInfo->regionCount);
            for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; ++i) {
                VkBufferCopy r{};
                r.srcOffset = pCopyBufferInfo->pRegions[i].srcOffset;
                r.dstOffset = pCopyBufferInfo->pRegions[i].dstOffset;
                r.size = pCopyBufferInfo->pRegions[i].size;
                op.regions.push_back(r);
            }
        }
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) {
        if (dstate->next.CmdCopyBuffer2) {
            dstate->next.CmdCopyBuffer2(commandBuffer, pCopyBufferInfo);
        } else if (dstate->next.CmdCopyBuffer && pCopyBufferInfo->regionCount > 0) {
            std::vector<VkBufferCopy> regs(pCopyBufferInfo->regionCount);
            for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; ++i) {
                regs[i].srcOffset = pCopyBufferInfo->pRegions[i].srcOffset;
                regs[i].dstOffset = pCopyBufferInfo->pRegions[i].dstOffset;
                regs[i].size = pCopyBufferInfo->pRegions[i].size;
            }
            dstate->next.CmdCopyBuffer(
                commandBuffer, pCopyBufferInfo->srcBuffer, pCopyBufferInfo->dstBuffer,
                pCopyBufferInfo->regionCount, regs.data()
            );
        }
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdFillBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize size,
    uint32_t data
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdFillBuffer) dstate->next.CmdFillBuffer(commandBuffer, dstBuffer, dstOffset, size, data);
        return;
    }
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(dstBuffer));
        if (dit != dstate->buffers.end() &&
            (dit->second.owner_device > 0 || dit->second.latest_valid_device > 0)) {
            touches_secondary = true;
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::FillBuffer;
        op.dst_buffer = dstBuffer;
        op.fill_offset = dstOffset;
        op.fill_size = size;
        op.fill_data = data;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdFillBuffer) {
        dstate->next.CmdFillBuffer(commandBuffer, dstBuffer, dstOffset, size, data);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdUpdateBuffer(
    VkCommandBuffer commandBuffer,
    VkBuffer dstBuffer,
    VkDeviceSize dstOffset,
    VkDeviceSize dataSize,
    const void* pData
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdUpdateBuffer) {
            dstate->next.CmdUpdateBuffer(commandBuffer, dstBuffer, dstOffset, dataSize, pData);
        }
        return;
    }
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto dit = dstate->buffers.find(reinterpret_cast<uint64_t>(dstBuffer));
        if (dit != dstate->buffers.end() &&
            (dit->second.owner_device > 0 || dit->second.latest_valid_device > 0)) {
            touches_secondary = true;
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::UpdateBuffer;
        op.dst_buffer = dstBuffer;
        op.fill_offset = dstOffset;
        if (pData && dataSize > 0) {
            const auto* bytes = static_cast<const uint8_t*>(pData);
            op.update_bytes.assign(bytes, bytes + dataSize);
        }
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdUpdateBuffer) {
        dstate->next.CmdUpdateBuffer(commandBuffer, dstBuffer, dstOffset, dataSize, pData);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdDispatchIndirect(
    VkCommandBuffer commandBuffer,
    VkBuffer buffer,
    VkDeviceSize offset
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdDispatchIndirect) dstate->next.CmdDispatchIndirect(commandBuffer, buffer, offset);
        return;
    }
    bool touches_secondary = false;
    {
        std::shared_lock<std::shared_mutex> dlock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(buffer));
        if (it != dstate->buffers.end() &&
            (it->second.owner_device > 0 || it->second.latest_valid_device > 0)) {
            touches_secondary = true;
        }
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        if (touches_secondary) cb.has_cross_gpu_ops = true;
        RecordedOp op{};
        op.kind = RecordedOp::Kind::DispatchIndirect;
        op.pipeline = cb.bound_pipeline;
        op.layout = cb.bound_layout;
        op.bound_sets = cb.bound_sets;
        op.pushed_bindings = cb.pushed_bindings;
        op.push_constants = cb.push_constants;
        op.indirect_buffer = buffer;
        op.indirect_offset = offset;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdDispatchIndirect) {
        dstate->next.CmdDispatchIndirect(commandBuffer, buffer, offset);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPipelineBarrier(
    VkCommandBuffer commandBuffer,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdPipelineBarrier) {
            dstate->next.CmdPipelineBarrier(
                commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, pBufferMemoryBarriers,
                imageMemoryBarrierCount, pImageMemoryBarriers
            );
        }
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdPipelineBarrier) {
        dstate->next.CmdPipelineBarrier(
            commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, pBufferMemoryBarriers,
            imageMemoryBarrierCount, pImageMemoryBarriers
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdPipelineBarrier2(
    VkCommandBuffer commandBuffer,
    const VkDependencyInfo* pDependencyInfo
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdPipelineBarrier2) {
            dstate->next.CmdPipelineBarrier2(commandBuffer, pDependencyInfo);
        }
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdPipelineBarrier2) {
        dstate->next.CmdPipelineBarrier2(commandBuffer, pDependencyInfo);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdSetEvent(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags stageMask
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdSetEvent) dstate->next.CmdSetEvent(commandBuffer, event, stageMask);
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdSetEvent) {
        dstate->next.CmdSetEvent(commandBuffer, event, stageMask);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdResetEvent(
    VkCommandBuffer commandBuffer,
    VkEvent event,
    VkPipelineStageFlags stageMask
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdResetEvent) dstate->next.CmdResetEvent(commandBuffer, event, stageMask);
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdResetEvent) {
        dstate->next.CmdResetEvent(commandBuffer, event, stageMask);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdWaitEvents(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask,
    uint32_t memoryBarrierCount,
    const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdWaitEvents) {
            dstate->next.CmdWaitEvents(
                commandBuffer, eventCount, pEvents, srcStageMask, dstStageMask,
                memoryBarrierCount, pMemoryBarriers,
                bufferMemoryBarrierCount, pBufferMemoryBarriers,
                imageMemoryBarrierCount, pImageMemoryBarriers
            );
        }
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdWaitEvents) {
        dstate->next.CmdWaitEvents(
            commandBuffer, eventCount, pEvents, srcStageMask, dstStageMask,
            memoryBarrierCount, pMemoryBarriers,
            bufferMemoryBarrierCount, pBufferMemoryBarriers,
            imageMemoryBarrierCount, pImageMemoryBarriers
        );
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdWaitEvents2(
    VkCommandBuffer commandBuffer,
    uint32_t eventCount,
    const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        if (dstate->next.CmdWaitEvents2) {
            dstate->next.CmdWaitEvents2(commandBuffer, eventCount, pEvents, pDependencyInfos);
        }
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> clock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::PipelineBarrier;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward && dstate->next.CmdWaitEvents2) {
        dstate->next.CmdWaitEvents2(commandBuffer, eventCount, pEvents, pDependencyInfos);
    }
}

VKAPI_ATTR void VKAPI_CALL vkpool_CmdDispatch(
    VkCommandBuffer commandBuffer,
    uint32_t groupCountX,
    uint32_t groupCountY,
    uint32_t groupCountZ
) {
    DeviceState* dstate = get_device_state(commandBuffer);
    if (!dstate) return;
    dstate->total_dispatches.fetch_add(1, std::memory_order_relaxed);
    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        dstate->next.CmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
        return;
    }
    bool forward = true;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto& cb = dstate->cmd_buffers[commandBuffer];
        RecordedOp op{};
        op.kind = RecordedOp::Kind::Dispatch;
        op.pipeline = cb.bound_pipeline;
        op.layout = cb.bound_layout;
        op.bound_sets = cb.bound_sets;
        op.pushed_bindings = cb.pushed_bindings;
        op.push_constants = cb.push_constants;
        op.group_x = groupCountX;
        op.group_y = groupCountY;
        op.group_z = groupCountZ;
        cb.ops.push_back(std::move(op));
        forward = !cb.has_cross_gpu_ops;
    }
    if (forward) {
        dstate->next.CmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_CreateSemaphore(
    VkDevice device,
    const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSemaphore* pSemaphore
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.CreateSemaphore) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = dstate->next.CreateSemaphore(device, pCreateInfo, pAllocator, pSemaphore);
    if (res == VK_SUCCESS && pSemaphore && pCreateInfo) {
        bool is_timeline = false;
        uint64_t initial_val = 0;
        const auto* ext = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
        while (ext) {
            if (ext->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
                const auto* stci = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(ext);
                if (stci->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                    is_timeline = true;
                    initial_val = stci->initialValue;
                }
                break;
            }
            ext = ext->pNext;
        }
        auto rec = std::make_unique<SemaphoreRecord>();
        rec->is_timeline = is_timeline;
        rec->host_value = initial_val;
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->semaphores[reinterpret_cast<uint64_t>(*pSemaphore)] = std::move(rec);
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL vkpool_DestroySemaphore(
    VkDevice device,
    VkSemaphore semaphore,
    const VkAllocationCallbacks* pAllocator
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return;
    if (semaphore != VK_NULL_HANDLE) {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        dstate->semaphores.erase(reinterpret_cast<uint64_t>(semaphore));
    }
    if (dstate->next.DestroySemaphore) {
        dstate->next.DestroySemaphore(device, semaphore, pAllocator);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_GetSemaphoreCounterValue(
    VkDevice device,
    VkSemaphore semaphore,
    uint64_t* pValue
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pValue) return VK_ERROR_INITIALIZATION_FAILED;
    if (dstate->next.GetSemaphoreCounterValue) {
        return dstate->next.GetSemaphoreCounterValue(device, semaphore, pValue);
    }
    std::shared_lock<std::shared_mutex> lock(dstate->mu);
    auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(semaphore));
    if (it == dstate->semaphores.end()) return VK_ERROR_UNKNOWN;
    std::lock_guard<std::mutex> slock(it->second->mu);
    *pValue = it->second->host_value;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_SignalSemaphore(
    VkDevice device,
    const VkSemaphoreSignalInfo* pSignalInfo
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pSignalInfo) return VK_ERROR_INITIALIZATION_FAILED;
    {
        std::shared_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(pSignalInfo->semaphore));
        if (it != dstate->semaphores.end()) {
            std::lock_guard<std::mutex> slock(it->second->mu);
            if (pSignalInfo->value > it->second->host_value) {
                it->second->host_value = pSignalInfo->value;
            }
            it->second->cv.notify_all();
        }
    }
    if (dstate->next.SignalSemaphore) {
        return dstate->next.SignalSemaphore(device, pSignalInfo);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_WaitSemaphores(
    VkDevice device,
    const VkSemaphoreWaitInfo* pWaitInfo,
    uint64_t timeout
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pWaitInfo) return VK_ERROR_INITIALIZATION_FAILED;
    if (dstate->next.WaitSemaphores) {
        return dstate->next.WaitSemaphores(device, pWaitInfo, timeout);
    }
    // Host-side fallback when ICD lacks vkWaitSemaphores
    const auto deadline = (timeout == UINT64_MAX)
        ? std::chrono::steady_clock::time_point::max()
        : std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout);
    const bool wait_any = (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) != 0;
    for (;;) {
        uint32_t satisfied = 0;
        {
            std::shared_lock<std::shared_mutex> lock(dstate->mu);
            for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
                auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(pWaitInfo->pSemaphores[i]));
                if (it == dstate->semaphores.end()) continue;
                std::lock_guard<std::mutex> slock(it->second->mu);
                if (it->second->host_value >= pWaitInfo->pValues[i]) {
                    ++satisfied;
                }
            }
        }
        if (wait_any ? (satisfied > 0) : (satisfied == pWaitInfo->semaphoreCount)) {
            return VK_SUCCESS;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return VK_TIMEOUT;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL vkpool_GetBufferDeviceAddress(
    VkDevice device,
    const VkBufferDeviceAddressInfo* pInfo
) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate || !pInfo || !dstate->next.GetBufferDeviceAddress) return 0;
    {
        std::unique_lock<std::shared_mutex> lock(dstate->mu);
        auto it = dstate->buffers.find(reinterpret_cast<uint64_t>(pInfo->buffer));
        if (it != dstate->buffers.end()) {
            it->second.uses_bda = true;
        }
    }
    return dstate->next.GetBufferDeviceAddress(device, pInfo);
}

static VkResult replay_command_buffer_ops(DeviceState* dstate, VkQueue queue, VkCommandBuffer cmd_buf) {
    std::vector<RecordedOp> ops;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        auto it = dstate->cmd_buffers.find(cmd_buf);
        if (it != dstate->cmd_buffers.end()) {
            ops = it->second.ops;
        }
    }

    size_t idx = 0;
    while (idx < ops.size()) {
        if (ops[idx].kind == RecordedOp::Kind::CopyBuffer) {
            VkResult res = replay_copy_op(dstate, queue, ops[idx]);
            if (res != VK_SUCCESS) return res;
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::FillBuffer) {
            VkResult res = replay_fill_op(dstate, queue, ops[idx]);
            if (res != VK_SUCCESS) return res;
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::UpdateBuffer) {
            VkResult res = replay_update_op(dstate, queue, ops[idx]);
            if (res != VK_SUCCESS) return res;
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::CopyBufferToImage) {
            VkBuffer real_buf = VK_NULL_HANDLE;
            VkResult res = materialize_buffer_on_device(dstate, queue, ops[idx].src_buffer, 0, &real_buf);
            if (res != VK_SUCCESS) return res;
            const auto& op = ops[idx];
            res = primary_submit_one_shot(dstate, queue, [&](VkCommandBuffer cmd) {
                dstate->next.CmdCopyBufferToImage(
                    cmd, real_buf, op.image, op.image_layout,
                    static_cast<uint32_t>(op.img_regions.size()), op.img_regions.data()
                );
            });
            if (res != VK_SUCCESS) return res;
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::CopyImageToBuffer) {
            VkBuffer real_buf = VK_NULL_HANDLE;
            VkResult res = materialize_buffer_on_device(dstate, queue, ops[idx].dst_buffer, 0, &real_buf);
            if (res != VK_SUCCESS) return res;
            const auto& op = ops[idx];
            res = primary_submit_one_shot(dstate, queue, [&](VkCommandBuffer cmd) {
                dstate->next.CmdCopyImageToBuffer(
                    cmd, op.image, op.image_layout, real_buf,
                    static_cast<uint32_t>(op.img_regions.size()), op.img_regions.data()
                );
            });
            if (res != VK_SUCCESS) return res;
            {
                std::unique_lock<std::shared_mutex> lock(dstate->mu);
                auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(op.dst_buffer));
                if (bit != dstate->buffers.end()) bit->second.latest_valid_device = 0;
            }
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::PipelineBarrier) {
            ++idx;
            continue;
        }
        if (ops[idx].kind == RecordedOp::Kind::DispatchIndirect) {
            PreparedDispatch pd = plan_recorded_dispatch(dstate, ops[idx]);
            if (pd.is_purely_local_gpu0 || pd.force_gpu0) {
                for (const auto& bo : pd.bound_ops) {
                    VkBuffer real_b = VK_NULL_HANDLE;
                    VkResult mres = materialize_buffer_on_device(dstate, queue, bo.orig_buf, 0, &real_b);
                    if (mres != VK_SUCCESS) return mres;
                }
                VkBuffer real_indirect = VK_NULL_HANDLE;
                VkResult res = materialize_buffer_on_device(
                    dstate, queue, ops[idx].indirect_buffer, 0, &real_indirect
                );
                if (res != VK_SUCCESS) return res;
                const auto& op = ops[idx];
                std::vector<VkDescriptorBufferInfo> push_dbis;
                std::vector<VkWriteDescriptorSet> push_writes;
                if (!op.pushed_bindings.empty()) {
                    push_dbis.reserve(op.pushed_bindings.size());
                    push_writes.reserve(op.pushed_bindings.size());
                    for (const auto& [bidx, binfo] : op.pushed_bindings) {
                        VkBuffer real_b = VK_NULL_HANDLE;
                        VkResult mres = materialize_buffer_on_device(dstate, queue, binfo.buffer, 0, &real_b);
                        if (mres != VK_SUCCESS) return mres;
                        push_dbis.push_back(VkDescriptorBufferInfo{ real_b, binfo.offset, binfo.range });
                        VkWriteDescriptorSet w{};
                        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstBinding = bidx;
                        w.descriptorCount = 1;
                        w.descriptorType = binfo.type;
                        w.pBufferInfo = &push_dbis.back();
                        push_writes.push_back(w);
                    }
                }
                res = primary_submit_one_shot(dstate, queue, [&](VkCommandBuffer cmd) {
                    dstate->next.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.pipeline);
                    if (!op.bound_sets.empty()) {
                        dstate->next.CmdBindDescriptorSets(
                            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.layout,
                            0, static_cast<uint32_t>(op.bound_sets.size()), op.bound_sets.data(),
                            0, nullptr
                        );
                    }
                    if (!push_writes.empty() && dstate->next.CmdPushDescriptorSetKHR) {
                        dstate->next.CmdPushDescriptorSetKHR(
                            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.layout,
                            0, static_cast<uint32_t>(push_writes.size()), push_writes.data()
                        );
                    }
                    if (!op.push_constants.empty()) {
                        dstate->next.CmdPushConstants(
                            cmd, op.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, static_cast<uint32_t>(op.push_constants.size()), op.push_constants.data()
                        );
                    }
                    dstate->next.CmdDispatchIndirect(cmd, real_indirect, op.indirect_offset);
                });
                if (res != VK_SUCCESS) return res;
                if (pd.force_gpu0) {
                    std::unique_lock<std::shared_mutex> lock(dstate->mu);
                    for (const auto& bo : pd.bound_ops) {
                        if (!bo.is_pinned_weight) {
                            auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(bo.orig_buf));
                            if (bit != dstate->buffers.end()) bit->second.latest_valid_device = 0;
                        }
                    }
                }
            } else {
                const uint32_t exec_dev = (pd.target_dev > 0) ? pd.target_dev : 1u;
                VkResult res = execute_secondary_dispatch_indirect(dstate, queue, exec_dev, pd);
                if (res != VK_SUCCESS) return res;
            }
            ++idx;
            continue;
        }

        PreparedDispatch first = plan_recorded_dispatch(dstate, ops[idx]);
        if (first.is_purely_local_gpu0 || first.force_gpu0) {
            std::vector<PreparedDispatch> gpu0_batch;
            gpu0_batch.push_back(std::move(first));
            ++idx;
            while (idx < ops.size() && ops[idx].kind == RecordedOp::Kind::Dispatch) {
                PreparedDispatch next_pd = plan_recorded_dispatch(dstate, ops[idx]);
                if (!next_pd.is_purely_local_gpu0 && !next_pd.force_gpu0) break;
                gpu0_batch.push_back(std::move(next_pd));
                ++idx;
            }

            std::vector<std::vector<VkDescriptorBufferInfo>> all_push_dbis(gpu0_batch.size());
            std::vector<std::vector<VkWriteDescriptorSet>> all_push_writes(gpu0_batch.size());
            for (size_t d = 0; d < gpu0_batch.size(); ++d) {
                const auto& pd = gpu0_batch[d];
                if (pd.force_gpu0 && !pd.is_purely_local_gpu0) {
                    for (const auto& bo : pd.bound_ops) {
                        VkBuffer real_b = VK_NULL_HANDLE;
                        VkResult mres = materialize_buffer_on_device(dstate, queue, bo.orig_buf, 0, &real_b);
                        if (mres != VK_SUCCESS) return mres;
                    }
                }
                const auto& op = *pd.op;
                if (!op.pushed_bindings.empty()) {
                    all_push_dbis[d].reserve(op.pushed_bindings.size());
                    all_push_writes[d].reserve(op.pushed_bindings.size());
                    for (const auto& [bidx, binfo] : op.pushed_bindings) {
                        VkBuffer real_b = VK_NULL_HANDLE;
                        VkResult mres = materialize_buffer_on_device(dstate, queue, binfo.buffer, 0, &real_b);
                        if (mres != VK_SUCCESS) return mres;
                        all_push_dbis[d].push_back(VkDescriptorBufferInfo{ real_b, binfo.offset, binfo.range });
                        VkWriteDescriptorSet w{};
                        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstBinding = bidx;
                        w.descriptorCount = 1;
                        w.descriptorType = binfo.type;
                        w.pBufferInfo = &all_push_dbis[d].back();
                        all_push_writes[d].push_back(w);
                    }
                }
            }

            VkResult res = primary_submit_one_shot(dstate, queue, [&](VkCommandBuffer cmd) {
                VkPipeline last_pipe = VK_NULL_HANDLE;
                VkPipelineLayout last_pl = VK_NULL_HANDLE;
                std::vector<uint8_t> last_pc;
                for (size_t d = 0; d < gpu0_batch.size(); ++d) {
                    if (d > 0) {
                        VkMemoryBarrier mb{};
                        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                        dstate->next.CmdPipelineBarrier(
                            cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &mb, 0, nullptr, 0, nullptr
                        );
                    }
                    const auto& op = *gpu0_batch[d].op;
                    if (op.pipeline != last_pipe) {
                        dstate->next.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.pipeline);
                        last_pipe = op.pipeline;
                    }
                    if (!op.bound_sets.empty()) {
                        dstate->next.CmdBindDescriptorSets(
                            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.layout,
                            0, static_cast<uint32_t>(op.bound_sets.size()), op.bound_sets.data(),
                            0, nullptr
                        );
                    }
                    if (!all_push_writes[d].empty() && dstate->next.CmdPushDescriptorSetKHR) {
                        dstate->next.CmdPushDescriptorSetKHR(
                            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.layout,
                            0, static_cast<uint32_t>(all_push_writes[d].size()), all_push_writes[d].data()
                        );
                    }
                    if (!op.push_constants.empty() && (op.layout != last_pl || op.push_constants != last_pc)) {
                        dstate->next.CmdPushConstants(
                            cmd, op.layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, static_cast<uint32_t>(op.push_constants.size()), op.push_constants.data()
                        );
                        last_pl = op.layout;
                        last_pc = op.push_constants;
                    }
                    dstate->next.CmdDispatch(cmd, op.group_x, op.group_y, op.group_z);
                }
            });
            if (res != VK_SUCCESS) return res;
            {
                std::unique_lock<std::shared_mutex> lock(dstate->mu);
                for (const auto& pd : gpu0_batch) {
                    if (!pd.force_gpu0) continue;
                    for (const auto& bo : pd.bound_ops) {
                        if (!bo.is_pinned_weight) {
                            auto bit = dstate->buffers.find(reinterpret_cast<uint64_t>(bo.orig_buf));
                            if (bit != dstate->buffers.end()) bit->second.latest_valid_device = 0;
                        }
                    }
                }
            }
            continue;
        }

        // Batch consecutive dispatches targeting the same secondary GPU `exec_dev`
        const uint32_t exec_dev = (first.target_dev > 0) ? first.target_dev : 1u;
        std::vector<PreparedDispatch> batch;
        batch.push_back(std::move(first));
        ++idx;
        while (idx < ops.size() && ops[idx].kind == RecordedOp::Kind::Dispatch) {
            PreparedDispatch next_pd = plan_recorded_dispatch(dstate, ops[idx]);
            if (next_pd.is_purely_local_gpu0 || next_pd.force_gpu0) break;
            const uint32_t next_dev = (next_pd.target_dev > 0) ? next_pd.target_dev : 1u;
            if (next_dev != exec_dev) break;
            batch.push_back(std::move(next_pd));
            ++idx;
        }

        VkResult res = execute_secondary_dispatch_batch(dstate, queue, exec_dev, batch);
        if (res != VK_SUCCESS) return res;
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_QueueSubmit(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo* pSubmits,
    VkFence fence
) {
    DeviceState* dstate = get_device_state(queue);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    write_pid_telemetry(dstate, false);

    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire)) {
        return dstate->next.QueueSubmit(queue, submitCount, pSubmits, fence);
    }

    bool any_cross_gpu = false;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        for (uint32_t s = 0; s < submitCount; ++s) {
            for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; ++c) {
                auto it = dstate->cmd_buffers.find(pSubmits[s].pCommandBuffers[c]);
                if (it != dstate->cmd_buffers.end() && it->second.has_cross_gpu_ops) {
                    any_cross_gpu = true;
                    break;
                }
            }
            if (any_cross_gpu) break;
        }
    }

    if (!any_cross_gpu) {
        return dstate->next.QueueSubmit(queue, submitCount, pSubmits, fence);
    }

    // Opt 3: Replay ops in exact order, bridging wait/signal semaphores around each submit
    for (uint32_t s = 0; s < submitCount; ++s) {
        const auto& sub = pSubmits[s];
        if (sub.waitSemaphoreCount > 0 && sub.pWaitSemaphores) {
            const VkTimelineSemaphoreSubmitInfo* ts_info = nullptr;
            const auto* ext = reinterpret_cast<const VkBaseInStructure*>(sub.pNext);
            while (ext) {
                if (ext->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    ts_info = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(ext);
                    break;
                }
                ext = ext->pNext;
            }
            VkTimelineSemaphoreSubmitInfo wait_ts{};
            VkSubmitInfo wait_si{};
            wait_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            if (ts_info) {
                wait_ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                wait_ts.waitSemaphoreValueCount = ts_info->waitSemaphoreValueCount;
                wait_ts.pWaitSemaphoreValues = ts_info->pWaitSemaphoreValues;
                wait_si.pNext = &wait_ts;
            }
            wait_si.waitSemaphoreCount = sub.waitSemaphoreCount;
            wait_si.pWaitSemaphores = sub.pWaitSemaphores;
            wait_si.pWaitDstStageMask = sub.pWaitDstStageMask;
            VkResult wr = dstate->next.QueueSubmit(queue, 1, &wait_si, VK_NULL_HANDLE);
            if (wr != VK_SUCCESS) return wr;
            if (dstate->next.QueueWaitIdle) dstate->next.QueueWaitIdle(queue);
        }

        for (uint32_t c = 0; c < sub.commandBufferCount; ++c) {
            VkResult res = replay_command_buffer_ops(dstate, queue, sub.pCommandBuffers[c]);
            if (res != VK_SUCCESS) return res;
        }
        VkResult fres = flush_all_secondary_slots(dstate);
        if (fres != VK_SUCCESS) return fres;

        if (sub.signalSemaphoreCount > 0 && sub.pSignalSemaphores) {
            const VkTimelineSemaphoreSubmitInfo* ts_info = nullptr;
            const auto* ext = reinterpret_cast<const VkBaseInStructure*>(sub.pNext);
            while (ext) {
                if (ext->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    ts_info = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(ext);
                    break;
                }
                ext = ext->pNext;
            }
            VkTimelineSemaphoreSubmitInfo sig_ts{};
            VkSubmitInfo sig_si{};
            sig_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            if (ts_info) {
                sig_ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                sig_ts.signalSemaphoreValueCount = ts_info->signalSemaphoreValueCount;
                sig_ts.pSignalSemaphoreValues = ts_info->pSignalSemaphoreValues;
                sig_si.pNext = &sig_ts;
            }
            sig_si.signalSemaphoreCount = sub.signalSemaphoreCount;
            sig_si.pSignalSemaphores = sub.pSignalSemaphores;
            const VkFence use_fence = (s + 1 == submitCount) ? fence : VK_NULL_HANDLE;
            VkResult sr = dstate->next.QueueSubmit(queue, 1, &sig_si, use_fence);
            if (sr != VK_SUCCESS) return sr;
            if (ts_info && ts_info->pSignalSemaphoreValues) {
                std::shared_lock<std::shared_mutex> lock(dstate->mu);
                for (uint32_t k = 0; k < sub.signalSemaphoreCount && k < ts_info->signalSemaphoreValueCount; ++k) {
                    auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(sub.pSignalSemaphores[k]));
                    if (it != dstate->semaphores.end() && it->second->is_timeline) {
                        std::lock_guard<std::mutex> slock(it->second->mu);
                        if (ts_info->pSignalSemaphoreValues[k] > it->second->host_value) {
                            it->second->host_value = ts_info->pSignalSemaphoreValues[k];
                        }
                        it->second->cv.notify_all();
                    }
                }
            }
            if (use_fence != VK_NULL_HANDLE) return VK_SUCCESS;
        }
    }

    if (fence != VK_NULL_HANDLE) {
        return dstate->next.QueueSubmit(queue, 0, nullptr, fence);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_QueueSubmit2(
    VkQueue queue,
    uint32_t submitCount,
    const VkSubmitInfo2* pSubmits,
    VkFence fence
) {
    DeviceState* dstate = get_device_state(queue);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    write_pid_telemetry(dstate, false);

    if (!dstate->has_secondary_allocs.load(std::memory_order_acquire) && dstate->next.QueueSubmit2) {
        return dstate->next.QueueSubmit2(queue, submitCount, pSubmits, fence);
    }

    bool any_cross_gpu = false;
    {
        std::lock_guard<std::mutex> lock(dstate->cmd_mu);
        for (uint32_t s = 0; s < submitCount; ++s) {
            for (uint32_t c = 0; c < pSubmits[s].commandBufferInfoCount; ++c) {
                auto it = dstate->cmd_buffers.find(pSubmits[s].pCommandBufferInfos[c].commandBuffer);
                if (it != dstate->cmd_buffers.end() && it->second.has_cross_gpu_ops) {
                    any_cross_gpu = true;
                    break;
                }
            }
            if (any_cross_gpu) break;
        }
    }

    if (!any_cross_gpu && dstate->next.QueueSubmit2) {
        return dstate->next.QueueSubmit2(queue, submitCount, pSubmits, fence);
    }

    for (uint32_t s = 0; s < submitCount; ++s) {
        const auto& sub = pSubmits[s];

        // 1. Wait on timeline & binary wait semaphores before cross-GPU replay
        std::vector<VkSemaphore> tl_wait_sems;
        std::vector<uint64_t> tl_wait_vals;
        std::vector<VkSemaphore> bin_wait_sems;
        std::vector<VkPipelineStageFlags> bin_wait_stages;
        {
            std::shared_lock<std::shared_mutex> lock(dstate->mu);
            for (uint32_t w = 0; w < sub.waitSemaphoreInfoCount; ++w) {
                const auto& wi = sub.pWaitSemaphoreInfos[w];
                auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(wi.semaphore));
                if (it != dstate->semaphores.end() && it->second->is_timeline) {
                    tl_wait_sems.push_back(wi.semaphore);
                    tl_wait_vals.push_back(wi.value);
                } else {
                    bin_wait_sems.push_back(wi.semaphore);
                    bin_wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                }
            }
        }
        if (!tl_wait_sems.empty()) {
            VkSemaphoreWaitInfo swi{};
            swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.semaphoreCount = static_cast<uint32_t>(tl_wait_sems.size());
            swi.pSemaphores = tl_wait_sems.data();
            swi.pValues = tl_wait_vals.data();
            VkResult wr = vkpool_WaitSemaphores(dstate->primary_device, &swi, UINT64_MAX);
            if (wr != VK_SUCCESS) return wr;
        }
        if (!bin_wait_sems.empty()) {
            VkSubmitInfo wait_si{};
            wait_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            wait_si.waitSemaphoreCount = static_cast<uint32_t>(bin_wait_sems.size());
            wait_si.pWaitSemaphores = bin_wait_sems.data();
            wait_si.pWaitDstStageMask = bin_wait_stages.data();
            VkResult wr = dstate->next.QueueSubmit(queue, 1, &wait_si, VK_NULL_HANDLE);
            if (wr != VK_SUCCESS) return wr;
            if (dstate->next.QueueWaitIdle) dstate->next.QueueWaitIdle(queue);
        }

        // 2. Replay command buffers in this submit
        for (uint32_t c = 0; c < sub.commandBufferInfoCount; ++c) {
            VkResult res = replay_command_buffer_ops(
                dstate, queue, sub.pCommandBufferInfos[c].commandBuffer
            );
            if (res != VK_SUCCESS) return res;
        }
        VkResult fres = flush_all_secondary_slots(dstate);
        if (fres != VK_SUCCESS) return fres;

        // 3. Signal timeline & binary signal semaphores
        std::vector<VkSemaphore> bin_sig_sems;
        for (uint32_t g = 0; g < sub.signalSemaphoreInfoCount; ++g) {
            const auto& si_info = sub.pSignalSemaphoreInfos[g];
            bool is_tl = false;
            {
                std::shared_lock<std::shared_mutex> lock(dstate->mu);
                auto it = dstate->semaphores.find(reinterpret_cast<uint64_t>(si_info.semaphore));
                is_tl = (it != dstate->semaphores.end() && it->second->is_timeline);
            }
            if (is_tl) {
                VkSemaphoreSignalInfo sig{};
                sig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
                sig.semaphore = si_info.semaphore;
                sig.value = si_info.value;
                VkResult sr = vkpool_SignalSemaphore(dstate->primary_device, &sig);
                if (sr != VK_SUCCESS) return sr;
            } else {
                bin_sig_sems.push_back(si_info.semaphore);
            }
        }
        if (!bin_sig_sems.empty()) {
            VkSubmitInfo sig_si{};
            sig_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sig_si.signalSemaphoreCount = static_cast<uint32_t>(bin_sig_sems.size());
            sig_si.pSignalSemaphores = bin_sig_sems.data();
            const VkFence use_fence = (s + 1 == submitCount) ? fence : VK_NULL_HANDLE;
            VkResult sr = dstate->next.QueueSubmit(queue, 1, &sig_si, use_fence);
            if (sr != VK_SUCCESS) return sr;
            if (use_fence != VK_NULL_HANDLE) return VK_SUCCESS;
        }
    }

    if (fence != VK_NULL_HANDLE) {
        return dstate->next.QueueSubmit(queue, 0, nullptr, fence);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_QueueWaitIdle(VkQueue queue) {
    DeviceState* dstate = get_device_state(queue);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult fres = flush_all_secondary_slots(dstate);
    VkResult nres = dstate->next.QueueWaitIdle ? dstate->next.QueueWaitIdle(queue) : VK_SUCCESS;
    return (fres != VK_SUCCESS) ? fres : nres;
}

VKAPI_ATTR VkResult VKAPI_CALL vkpool_DeviceWaitIdle(VkDevice device) {
    DeviceState* dstate = get_device_state(device);
    if (!dstate) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult fres = flush_all_secondary_slots(dstate);
    VkResult nres = dstate->next.DeviceWaitIdle ? dstate->next.DeviceWaitIdle(device) : VK_SUCCESS;
    write_pid_telemetry(dstate, true);
    return (fres != VK_SUCCESS) ? fres : nres;
}

// ---------------------------------------------------------------------------
// Dispatch Entry Points
// ---------------------------------------------------------------------------

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkpool_GetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (device != VK_NULL_HANDLE) {
        DeviceState* dstate = get_device_state(device);
        if (dstate && dstate->bypass) {
            if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
                return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetDeviceProcAddr);
            if (std::strcmp(pName, "vkDestroyDevice") == 0)
                return reinterpret_cast<PFN_vkVoidFunction>(vkpool_DestroyDevice);
            return dstate->next.GetDeviceProcAddr ? dstate->next.GetDeviceProcAddr(device, pName) : nullptr;
        }
    }
#define INTERCEPT_DEV(name) \
    if (std::strcmp(pName, "vk" #name) == 0) return reinterpret_cast<PFN_vkVoidFunction>(vkpool_##name)

    INTERCEPT_DEV(GetDeviceProcAddr);
    INTERCEPT_DEV(DestroyDevice);
    INTERCEPT_DEV(DeviceWaitIdle);
    INTERCEPT_DEV(GetDeviceQueue2);
    INTERCEPT_DEV(AllocateMemory);
    INTERCEPT_DEV(FreeMemory);
    INTERCEPT_DEV(MapMemory);
    INTERCEPT_DEV(UnmapMemory);
    INTERCEPT_DEV(FlushMappedMemoryRanges);
    INTERCEPT_DEV(InvalidateMappedMemoryRanges);
    INTERCEPT_DEV(CreateBuffer);
    INTERCEPT_DEV(BindBufferMemory);
    INTERCEPT_DEV(BindBufferMemory2);
    if (std::strcmp(pName, "vkBindBufferMemory2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_BindBufferMemory2);
    INTERCEPT_DEV(GetBufferMemoryRequirements2);
    if (std::strcmp(pName, "vkGetBufferMemoryRequirements2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetBufferMemoryRequirements2);
    INTERCEPT_DEV(DestroyBuffer);

    INTERCEPT_DEV(CreateShaderModule);
    INTERCEPT_DEV(DestroyShaderModule);
    INTERCEPT_DEV(CreateDescriptorSetLayout);
    INTERCEPT_DEV(DestroyDescriptorSetLayout);
    INTERCEPT_DEV(CreatePipelineLayout);
    INTERCEPT_DEV(DestroyPipelineLayout);
    INTERCEPT_DEV(CreateComputePipelines);
    INTERCEPT_DEV(DestroyPipeline);
    INTERCEPT_DEV(AllocateDescriptorSets);
    INTERCEPT_DEV(UpdateDescriptorSets);
    INTERCEPT_DEV(CmdPushDescriptorSetKHR);
    INTERCEPT_DEV(CreateDescriptorUpdateTemplate);
    if (std::strcmp(pName, "vkCreateDescriptorUpdateTemplateKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CreateDescriptorUpdateTemplate);
    INTERCEPT_DEV(DestroyDescriptorUpdateTemplate);
    if (std::strcmp(pName, "vkDestroyDescriptorUpdateTemplateKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_DestroyDescriptorUpdateTemplate);
    INTERCEPT_DEV(UpdateDescriptorSetWithTemplate);
    if (std::strcmp(pName, "vkUpdateDescriptorSetWithTemplateKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_UpdateDescriptorSetWithTemplate);
    INTERCEPT_DEV(CmdPushDescriptorSetWithTemplateKHR);
    INTERCEPT_DEV(AllocateCommandBuffers);
    INTERCEPT_DEV(ResetCommandPool);
    INTERCEPT_DEV(DestroyCommandPool);
    INTERCEPT_DEV(BeginCommandBuffer);
    INTERCEPT_DEV(ResetCommandBuffer);
    INTERCEPT_DEV(FreeCommandBuffers);
    INTERCEPT_DEV(CmdBindPipeline);
    INTERCEPT_DEV(CmdBindDescriptorSets);
    INTERCEPT_DEV(CmdPushConstants);
    INTERCEPT_DEV(CmdCopyBuffer);
    INTERCEPT_DEV(CmdCopyBuffer2);
    if (std::strcmp(pName, "vkCmdCopyBuffer2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CmdCopyBuffer2);
    INTERCEPT_DEV(CmdCopyBufferToImage);
    INTERCEPT_DEV(CmdCopyImageToBuffer);
    INTERCEPT_DEV(CmdFillBuffer);
    INTERCEPT_DEV(CmdUpdateBuffer);
    INTERCEPT_DEV(CmdDispatchIndirect);
    INTERCEPT_DEV(CmdPipelineBarrier);
    INTERCEPT_DEV(CmdPipelineBarrier2);
    if (std::strcmp(pName, "vkCmdPipelineBarrier2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CmdPipelineBarrier2);
    INTERCEPT_DEV(CmdSetEvent);
    INTERCEPT_DEV(CmdResetEvent);
    INTERCEPT_DEV(CmdWaitEvents);
    INTERCEPT_DEV(CmdWaitEvents2);
    if (std::strcmp(pName, "vkCmdWaitEvents2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CmdWaitEvents2);
    INTERCEPT_DEV(CmdDispatch);
    INTERCEPT_DEV(QueueSubmit);
    INTERCEPT_DEV(QueueSubmit2);
    INTERCEPT_DEV(QueueWaitIdle);
    if (std::strcmp(pName, "vkQueueSubmit2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_QueueSubmit2);
    INTERCEPT_DEV(CreateSemaphore);
    INTERCEPT_DEV(DestroySemaphore);
    INTERCEPT_DEV(WaitSemaphores);
    if (std::strcmp(pName, "vkWaitSemaphoresKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_WaitSemaphores);
    INTERCEPT_DEV(SignalSemaphore);
    if (std::strcmp(pName, "vkSignalSemaphoreKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_SignalSemaphore);
    INTERCEPT_DEV(GetSemaphoreCounterValue);
    if (std::strcmp(pName, "vkGetSemaphoreCounterValueKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetSemaphoreCounterValue);
    INTERCEPT_DEV(GetBufferDeviceAddress);
    if (std::strcmp(pName, "vkGetBufferDeviceAddressKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetBufferDeviceAddress);
#undef INTERCEPT_DEV

    DeviceState* dstate = get_device_state(device);
    if (!dstate || !dstate->next.GetDeviceProcAddr) return nullptr;
    return dstate->next.GetDeviceProcAddr(device, pName);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkpool_GetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_DestroyInstance);
    if (std::strcmp(pName, "vkEnumeratePhysicalDevices") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_EnumeratePhysicalDevices);
    if (std::strcmp(pName, "vkEnumeratePhysicalDeviceGroups") == 0 ||
        std::strcmp(pName, "vkEnumeratePhysicalDeviceGroupsKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_EnumeratePhysicalDeviceGroups);
    if (std::strcmp(pName, "vkGetPhysicalDeviceFeatures") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceFeatures);
    if (std::strcmp(pName, "vkGetPhysicalDeviceFeatures2") == 0 ||
        std::strcmp(pName, "vkGetPhysicalDeviceFeatures2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceFeatures2);
    if (std::strcmp(pName, "vkGetPhysicalDeviceProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceProperties);
    if (std::strcmp(pName, "vkGetPhysicalDeviceProperties2") == 0 ||
        std::strcmp(pName, "vkGetPhysicalDeviceProperties2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceProperties2);
    if (std::strcmp(pName, "vkGetPhysicalDeviceMemoryProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceMemoryProperties);
    if (std::strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2") == 0 ||
        std::strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetPhysicalDeviceMemoryProperties2);
    if (std::strcmp(pName, "vkCreateDevice") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_CreateDevice);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(vkpool_GetDeviceProcAddr);

    if (!instance) return nullptr;
    InstanceState* inst = get_instance_state(instance);
    if (!inst || !inst->next.GetInstanceProcAddr) return nullptr;
    return inst->next.GetInstanceProcAddr(instance, pName);
}

} // namespace

extern "C" {

VKPOOL_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
        pVersionStruct->pfnGetInstanceProcAddr = vkpool_GetInstanceProcAddr;
        pVersionStruct->pfnGetDeviceProcAddr = vkpool_GetDeviceProcAddr;
        pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"
