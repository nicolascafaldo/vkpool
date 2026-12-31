#include "vkpool/tensor_parallel.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace vkpool {

namespace {

uint64_t hash_tp_pipeline(
    uint32_t device_idx,
    const uint32_t* spirv_code,
    size_t spirv_byte_size,
    const char* entry_point,
    uint32_t binding_count,
    uint32_t push_constant_bytes
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* ptr, size_t len) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    mix(&device_idx, sizeof(device_idx));
    mix(&binding_count, sizeof(binding_count));
    mix(&push_constant_bytes, sizeof(push_constant_bytes));
    if (entry_point) mix(entry_point, std::strlen(entry_point));
    mix(spirv_code, spirv_byte_size);
    return h;
}

} // namespace

TensorParallelEngine::TensorParallelEngine(DeviceManager* devices, TransferEngine* transfer)
    : devices_(devices), transfer_(transfer) {
    if (!devices_ || devices_->device_count() == 0) return;

    const uint32_t n = devices_->device_count();
    exec_slots_.resize(n);
    partials_scratch_.resize(n);

    for (uint32_t i = 0; i < n; ++i) {
        auto& dev = devices_->device(i);
        auto& slot = exec_slots_[i];

        VkDescriptorPoolSize dps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64 };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 4;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        vkCreateDescriptorPool(dev.device, &dpci, nullptr, &slot.dpool);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = dev.compute_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        {
            std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
            vkAllocateCommandBuffers(dev.device, &cbai, &slot.cmd);
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(dev.device, &fci, nullptr, &slot.fence);

        // Pre-allocate persistently mapped host-cached buffer for fast All-Reduce
        VkBufferCreateInfo rbci{};
        rbci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        rbci.size = kFastReduceBytes;
        rbci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        rbci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev.device, &rbci, nullptr, &slot.reduce_buf) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev.device, slot.reduce_buf, &req);
            uint32_t mtype = DeviceManager::find_memory_type(
                dev.memory_properties, req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT
            );
            if (mtype == UINT32_MAX) {
                mtype = DeviceManager::find_memory_type(
                    dev.memory_properties, req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0
                );
            }
            if (mtype != UINT32_MAX) {
                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = req.size;
                mai.memoryTypeIndex = mtype;
                if (vkAllocateMemory(dev.device, &mai, nullptr, &slot.reduce_mem) == VK_SUCCESS &&
                    vkBindBufferMemory(dev.device, slot.reduce_buf, slot.reduce_mem, 0) == VK_SUCCESS &&
                    vkMapMemory(dev.device, slot.reduce_mem, 0, kFastReduceBytes, 0, &slot.reduce_mapped) == VK_SUCCESS) {
                    VkCommandPoolCreateInfo rcpci{};
                    rcpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                    rcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                    rcpci.queueFamilyIndex = dev.transfer_queue_family;
                    if (vkCreateCommandPool(dev.device, &rcpci, nullptr, &slot.reduce_cmd_pool) == VK_SUCCESS) {
                        VkCommandBufferAllocateInfo rcbai{};
                        rcbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                        rcbai.commandPool = slot.reduce_cmd_pool;
                        rcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                        rcbai.commandBufferCount = 2;
                        VkCommandBuffer cmds[2]{};
                        if (vkAllocateCommandBuffers(dev.device, &rcbai, cmds) == VK_SUCCESS) {
                            slot.reduce_dl_cmd = cmds[0];
                            slot.reduce_ul_cmd = cmds[1];
                        }
                    }
                    (void)vkCreateFence(dev.device, &fci, nullptr, &slot.reduce_fence);
                }
            }
        }
    }

    workers_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        workers_.emplace_back([this, i]() {
            uint64_t seen_gen = 0;
            while (true) {
                // Spin briefly for low-latency token-gen barriers, then sleep via C++20 atomic::wait
                uint64_t gen = task_gen_.load(std::memory_order_acquire);
                if (gen == seen_gen) {
                    for (int spin = 0; spin < 2048; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#endif
                        gen = task_gen_.load(std::memory_order_acquire);
                        if (gen != seen_gen || stop_workers_.load(std::memory_order_relaxed)) break;
                    }
                    while (gen == seen_gen && !stop_workers_.load(std::memory_order_acquire)) {
                        task_gen_.wait(seen_gen, std::memory_order_acquire);
                        gen = task_gen_.load(std::memory_order_acquire);
                    }
                }
                if (stop_workers_.load(std::memory_order_acquire)) break;
                seen_gen = gen;
                const auto* task = current_task_;
                if (task && *task) (*task)(i);
                if (workers_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    workers_remaining_.notify_one();
                }
            }
        });
    }
}

TensorParallelEngine::~TensorParallelEngine() {
    shutdown();
}

void TensorParallelEngine::shutdown() {
    stop_workers_.store(true, std::memory_order_release);
    task_gen_.fetch_add(1, std::memory_order_acq_rel);
    task_gen_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();

    if (devices_) {
        {
            std::lock_guard<std::mutex> lock(pipe_cache_mu_);
            for (auto& [k, cp] : pipe_cache_) {
                if (cp.device_idx < devices_->device_count()) {
                    VkDevice dev = devices_->device(cp.device_idx).device;
                    if (dev != VK_NULL_HANDLE) {
                        if (cp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev, cp.pipe, nullptr);
                        if (cp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, cp.pl, nullptr);
                        if (cp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, cp.dsl, nullptr);
                        if (cp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev, cp.sm, nullptr);
                    }
                }
            }
            pipe_cache_.clear();
        }
        for (uint32_t i = 0; i < exec_slots_.size(); ++i) {
            if (i >= devices_->device_count()) break;
            auto& dev = devices_->device(i);
            auto& slot = exec_slots_[i];
            if (dev.device == VK_NULL_HANDLE) continue;
            if (slot.reduce_fence != VK_NULL_HANDLE) vkDestroyFence(dev.device, slot.reduce_fence, nullptr);
            if (slot.reduce_cmd_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(dev.device, slot.reduce_cmd_pool, nullptr);
                slot.reduce_cmd_pool = VK_NULL_HANDLE;
                slot.reduce_dl_cmd = VK_NULL_HANDLE;
                slot.reduce_ul_cmd = VK_NULL_HANDLE;
            }
            if (slot.reduce_mapped) vkUnmapMemory(dev.device, slot.reduce_mem);
            if (slot.reduce_buf != VK_NULL_HANDLE) vkDestroyBuffer(dev.device, slot.reduce_buf, nullptr);
            if (slot.reduce_mem != VK_NULL_HANDLE) vkFreeMemory(dev.device, slot.reduce_mem, nullptr);

            if (slot.fence != VK_NULL_HANDLE) vkDestroyFence(dev.device, slot.fence, nullptr);
            if (slot.cmd != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(dev.device, dev.compute_cmd_pool, 1, &slot.cmd);
            }
            if (slot.dpool != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev.device, slot.dpool, nullptr);
        }
        devices_ = nullptr;
    }
    exec_slots_.clear();
}

void TensorParallelEngine::run_parallel_on_workers(const std::function<void(uint32_t)>& fn) {
    if (workers_.empty()) return;
    std::lock_guard<std::mutex> clock(caller_mu_);
    current_task_ = &fn;
    workers_remaining_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
    task_gen_.fetch_add(1, std::memory_order_acq_rel);
    task_gen_.notify_all();

    uint32_t rem = workers_remaining_.load(std::memory_order_acquire);
    for (int spin = 0; spin < 4096 && rem > 0; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
        rem = workers_remaining_.load(std::memory_order_acquire);
    }
    while (rem > 0) {
        workers_remaining_.wait(rem, std::memory_order_acquire);
        rem = workers_remaining_.load(std::memory_order_acquire);
    }
    current_task_ = nullptr;
}

VkResult TensorParallelEngine::get_or_create_pipeline(
    uint32_t device_idx,
    const uint32_t* spirv_code,
    size_t spirv_byte_size,
    const char* entry_point,
    uint32_t binding_count,
    uint32_t push_constant_bytes,
    CachedPipeline* out_cp
) {
    const uint64_t key = hash_tp_pipeline(
        device_idx, spirv_code, spirv_byte_size, entry_point, binding_count, push_constant_bytes
    );
    {
        std::lock_guard<std::mutex> lock(pipe_cache_mu_);
        auto it = pipe_cache_.find(key);
        if (it != pipe_cache_.end()) {
            *out_cp = it->second;
            return VK_SUCCESS;
        }
    }

    auto& dev = devices_->device(device_idx);
    CachedPipeline cp{};
    cp.device_idx = device_idx;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv_byte_size;
    smci.pCode = spirv_code;
    VkResult res = vkCreateShaderModule(dev.device, &smci, nullptr, &cp.sm);

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t b = 0; b < binding_count; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    if (dev.supports_push_descriptor && dev.pfn_cmd_push_descriptor_set) {
        dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        cp.uses_push_descriptor = true;
    }
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings.data();
    if (res == VK_SUCCESS) res = vkCreateDescriptorSetLayout(dev.device, &dslci, nullptr, &cp.dsl);

    VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_bytes };
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &cp.dsl;
    if (push_constant_bytes > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    if (res == VK_SUCCESS) res = vkCreatePipelineLayout(dev.device, &plci, nullptr, &cp.pl);

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cp.sm;
    cpci.stage.pName = entry_point;
    cpci.layout = cp.pl;
    if (res == VK_SUCCESS) res = vkCreateComputePipelines(dev.device, dev.pipeline_cache, 1, &cpci, nullptr, &cp.pipe);

    if (res != VK_SUCCESS) {
        if (cp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev.device, cp.pipe, nullptr);
        if (cp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev.device, cp.pl, nullptr);
        if (cp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev.device, cp.dsl, nullptr);
        if (cp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev.device, cp.sm, nullptr);
        return res;
    }

    {
        std::lock_guard<std::mutex> lock(pipe_cache_mu_);
        auto [it, inserted] = pipe_cache_.emplace(key, cp);
        if (!inserted) {
            if (cp.pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev.device, cp.pipe, nullptr);
            if (cp.pl != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev.device, cp.pl, nullptr);
            if (cp.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev.device, cp.dsl, nullptr);
            if (cp.sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev.device, cp.sm, nullptr);
            *out_cp = it->second;
            return VK_SUCCESS;
        }
    }
    *out_cp = cp;
    return VK_SUCCESS;
}

vkpool_result_t TensorParallelEngine::alloc_sharded(size_t shard_bytes, ShardedTensor* out_tensor) {
    if (!devices_ || !out_tensor || shard_bytes == 0 || devices_->device_count() == 0) {
        return VKPOOL_ERR_INVALID_ARG;
    }

    const uint32_t n = devices_->device_count();
    ShardedTensor t{};
    t.shard_bytes = shard_bytes;
    t.device_indices.resize(n);
    t.buffers.assign(n, VK_NULL_HANDLE);
    t.memories.assign(n, VK_NULL_HANDLE);

    for (uint32_t i = 0; i < n; ++i) {
        t.device_indices[i] = i;
        auto& dev = devices_->device(i);

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<size_t>(shard_bytes, 16);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (vkCreateBuffer(dev.device, &bci, nullptr, &t.buffers[i]) != VK_SUCCESS) {
            free_sharded(&t);
            return VKPOOL_ERR_VULKAN;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev.device, t.buffers[i], &req);
        uint32_t mtype = DeviceManager::find_memory_type(
            dev.memory_properties, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0
        );
        if (mtype == UINT32_MAX) {
            mtype = DeviceManager::find_memory_type(
                dev.memory_properties, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0
            );
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mtype;

        if (vkAllocateMemory(dev.device, &mai, nullptr, &t.memories[i]) != VK_SUCCESS ||
            vkBindBufferMemory(dev.device, t.buffers[i], t.memories[i], 0) != VK_SUCCESS) {
            free_sharded(&t);
            return VKPOOL_ERR_VULKAN;
        }
    }

    *out_tensor = std::move(t);
    return VKPOOL_OK;
}

void TensorParallelEngine::free_sharded(ShardedTensor* tensor) {
    if (!tensor || !devices_) return;
    for (size_t i = 0; i < tensor->device_indices.size(); ++i) {
        const uint32_t d = tensor->device_indices[i];
        if (d >= devices_->device_count()) continue;
        VkDevice dev = devices_->device(d).device;
        if (dev == VK_NULL_HANDLE) continue;
        if (i < tensor->buffers.size() && tensor->buffers[i] != VK_NULL_HANDLE) {
            if (d < exec_slots_.size()) {
                if (exec_slots_[d].cached_dl_buf == tensor->buffers[i]) {
                    exec_slots_[d].cached_dl_buf = VK_NULL_HANDLE;
                    exec_slots_[d].cached_dl_bytes = 0;
                }
                if (exec_slots_[d].cached_ul_buf == tensor->buffers[i]) {
                    exec_slots_[d].cached_ul_buf = VK_NULL_HANDLE;
                    exec_slots_[d].cached_ul_bytes = 0;
                }
            }
            vkDestroyBuffer(dev, tensor->buffers[i], nullptr);
        }
        if (i < tensor->memories.size() && tensor->memories[i] != VK_NULL_HANDLE) {
            vkFreeMemory(dev, tensor->memories[i], nullptr);
        }
    }
    *tensor = ShardedTensor{};
}

vkpool_result_t TensorParallelEngine::upload_shards(
    const ShardedTensor& tensor,
    const std::vector<const void*>& per_shard_src
) {
    if (!transfer_ || per_shard_src.size() != tensor.buffers.size()) {
        return VKPOOL_ERR_INVALID_ARG;
    }
    const size_t n = tensor.buffers.size();
    for (size_t i = 0; i < n; ++i) {
        if (!per_shard_src[i]) return VKPOOL_ERR_INVALID_ARG;
    }
    if (n > 1 && n <= workers_.size()) {
        std::vector<VkResult> res(n, VK_SUCCESS);
        run_parallel_on_workers([&](uint32_t i) {
            if (i >= n) return;
            res[i] = transfer_->upload_to_buffer(
                tensor.device_indices[i], tensor.buffers[i], 0, per_shard_src[i], tensor.shard_bytes
            );
        });
        for (VkResult r : res) {
            if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
        }
        return VKPOOL_OK;
    }
    for (size_t i = 0; i < n; ++i) {
        VkResult r = transfer_->upload_to_buffer(
            tensor.device_indices[i], tensor.buffers[i], 0, per_shard_src[i], tensor.shard_bytes
        );
        if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
    }
    return VKPOOL_OK;
}

vkpool_result_t TensorParallelEngine::broadcast_to_shards(
    const ShardedTensor& tensor,
    const void* src_host,
    size_t bytes
) {
    if (!transfer_ || !src_host || bytes > tensor.shard_bytes) return VKPOOL_ERR_INVALID_ARG;
    const size_t n = tensor.buffers.size();
    if (n > 1 && n <= workers_.size()) {
        std::vector<VkResult> res(n, VK_SUCCESS);
        run_parallel_on_workers([&](uint32_t i) {
            if (i >= n) return;
            res[i] = transfer_->upload_to_buffer(
                tensor.device_indices[i], tensor.buffers[i], 0, src_host, bytes
            );
        });
        for (VkResult r : res) {
            if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
        }
        return VKPOOL_OK;
    }
    for (size_t i = 0; i < n; ++i) {
        VkResult r = transfer_->upload_to_buffer(
            tensor.device_indices[i], tensor.buffers[i], 0, src_host, bytes
        );
        if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
    }
    return VKPOOL_OK;
}

vkpool_result_t TensorParallelEngine::download_shard(
    const ShardedTensor& tensor,
    uint32_t shard_idx,
    void* dst_host,
    size_t bytes
) {
    if (!transfer_ || !dst_host || shard_idx >= tensor.buffers.size() || bytes > tensor.shard_bytes) {
        return VKPOOL_ERR_INVALID_ARG;
    }
    VkResult r = transfer_->download_from_buffer(
        tensor.device_indices[shard_idx], tensor.buffers[shard_idx], 0, dst_host, bytes
    );
    return r == VK_SUCCESS ? VKPOOL_OK : VKPOOL_ERR_VULKAN;
}

vkpool_result_t TensorParallelEngine::dispatch_parallel_spirv(
    const uint32_t* spirv_code,
    size_t spirv_byte_size,
    const char* entry_point,
    const std::vector<const ShardedTensor*>& tensors,
    const void* push_constants,
    uint32_t push_constant_bytes,
    uint32_t group_x,
    uint32_t group_y,
    uint32_t group_z
) {
    if (!devices_ || !spirv_code || spirv_byte_size == 0 || !entry_point || tensors.empty()) {
        return VKPOOL_ERR_INVALID_ARG;
    }

    const uint32_t n = devices_->device_count();
    const uint32_t binding_count = static_cast<uint32_t>(tensors.size());
    VkResult inline_results[16] = {};
    std::vector<VkResult> heap_results;
    VkResult* results = inline_results;
    if (n > 16) {
        heap_results.assign(n, VK_SUCCESS);
        results = heap_results.data();
    }

    run_parallel_on_workers([&](uint32_t d) {
        auto& dev = devices_->device(d);
        auto& slot = exec_slots_[d];

        CachedPipeline cp{};
        VkResult res = get_or_create_pipeline(
            d, spirv_code, spirv_byte_size, entry_point, binding_count, push_constant_bytes, &cp
        );

        VkDescriptorSet dset = VK_NULL_HANDLE;
        if (res == VK_SUCCESS && !cp.uses_push_descriptor) {
            res = vkResetDescriptorPool(dev.device, slot.dpool, 0);
            if (res == VK_SUCCESS) {
                VkDescriptorSetAllocateInfo dsai{};
                dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                dsai.descriptorPool = slot.dpool;
                dsai.descriptorSetCount = 1;
                dsai.pSetLayouts = &cp.dsl;
                res = vkAllocateDescriptorSets(dev.device, &dsai, &dset);
            }
        }

        if (res == VK_SUCCESS) {
            slot.scratch_dbi.resize(binding_count);
            slot.scratch_writes.resize(binding_count);
            for (uint32_t b = 0; b < binding_count; ++b) {
                slot.scratch_dbi[b] = VkDescriptorBufferInfo{ tensors[b]->buffers[d], 0, tensors[b]->shard_bytes };
                slot.scratch_writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                slot.scratch_writes[b].pNext = nullptr;
                slot.scratch_writes[b].dstSet = dset;
                slot.scratch_writes[b].dstBinding = b;
                slot.scratch_writes[b].dstArrayElement = 0;
                slot.scratch_writes[b].descriptorCount = 1;
                slot.scratch_writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                slot.scratch_writes[b].pImageInfo = nullptr;
                slot.scratch_writes[b].pBufferInfo = &slot.scratch_dbi[b];
                slot.scratch_writes[b].pTexelBufferView = nullptr;
            }
            if (!cp.uses_push_descriptor) {
                vkUpdateDescriptorSets(dev.device, binding_count, slot.scratch_writes.data(), 0, nullptr);
            }

            std::lock_guard<std::mutex> qlock(*dev.compute_mutex);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(slot.cmd, 0);
            vkBeginCommandBuffer(slot.cmd, &bi);
            vkCmdBindPipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
            if (cp.uses_push_descriptor) {
                dev.pfn_cmd_push_descriptor_set(
                    slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pl,
                    0, binding_count, slot.scratch_writes.data()
                );
            } else {
                vkCmdBindDescriptorSets(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pl, 0, 1, &dset, 0, nullptr);
            }
            if (push_constants && push_constant_bytes > 0) {
                vkCmdPushConstants(slot.cmd, cp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_bytes, push_constants);
            }
            vkCmdDispatch(slot.cmd, group_x, group_y, group_z);
            vkEndCommandBuffer(slot.cmd);

            vkResetFences(dev.device, 1, &slot.fence);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &slot.cmd;
            res = vkQueueSubmit(dev.compute_queue, 1, &si, slot.fence);
            if (res == VK_SUCCESS) {
                res = vkWaitForFences(dev.device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
            }
        }
        results[d] = res;
    });

    for (uint32_t d = 0; d < n; ++d) {
        if (results[d] != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
    }
    return VKPOOL_OK;
}

vkpool_result_t TensorParallelEngine::all_reduce_f32(
    const ShardedTensor& tensor,
    size_t float_count,
    AllReduceOp op
) {
    if (!transfer_ || float_count == 0 || float_count * sizeof(float) > tensor.shard_bytes) {
        return VKPOOL_ERR_INVALID_ARG;
    }

    const size_t n = tensor.buffers.size();
    const size_t bytes = float_count * sizeof(float);

    // Fast zero-copy mapped path for hidden states <= kFastReduceBytes (4 MiB)
    bool use_fast = (bytes <= kFastReduceBytes && n <= exec_slots_.size());
    if (use_fast) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t d = tensor.device_indices[i];
            if (d >= exec_slots_.size() || !exec_slots_[d].reduce_mapped ||
                exec_slots_[d].reduce_dl_cmd == VK_NULL_HANDLE ||
                exec_slots_[d].reduce_ul_cmd == VK_NULL_HANDLE ||
                exec_slots_[d].reduce_fence == VK_NULL_HANDLE) {
                use_fast = false;
                break;
            }
        }
    }

    if (use_fast) {
        VkResult fast_res[16] = {};
        std::vector<VkResult> heap_fast;
        VkResult* res_arr = (n <= 16) ? fast_res : (heap_fast.assign(n, VK_SUCCESS), heap_fast.data());

        // 1. Parallel GPU -> persistently mapped host-cached buffer copy (cached CB avoids re-recording)
        run_parallel_on_workers([&](uint32_t i) {
            if (i >= n) return;
            const uint32_t d = tensor.device_indices[i];
            auto& dev = devices_->device(d);
            auto& slot = exec_slots_[d];

            if (slot.cached_dl_buf != tensor.buffers[i] || slot.cached_dl_bytes != bytes) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkResetCommandBuffer(slot.reduce_dl_cmd, 0);
                vkBeginCommandBuffer(slot.reduce_dl_cmd, &bi);
                VkBufferCopy reg{ 0, 0, bytes };
                vkCmdCopyBuffer(slot.reduce_dl_cmd, tensor.buffers[i], slot.reduce_buf, 1, &reg);
                vkEndCommandBuffer(slot.reduce_dl_cmd);
                slot.cached_dl_buf = tensor.buffers[i];
                slot.cached_dl_bytes = bytes;
            }

            vkResetFences(dev.device, 1, &slot.reduce_fence);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &slot.reduce_dl_cmd;
            VkResult r = VK_SUCCESS;
            {
                std::lock_guard<std::mutex> ql(*dev.transfer_mutex);
                r = vkQueueSubmit(dev.transfer_queue, 1, &si, slot.reduce_fence);
            }
            if (r == VK_SUCCESS) {
                r = vkWaitForFences(dev.device, 1, &slot.reduce_fence, VK_TRUE, UINT64_MAX);
            }
            res_arr[i] = r;
        });
        for (size_t i = 0; i < n; ++i) {
            if (res_arr[i] != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
        }

        // 2. Reduce in-place directly into slot 0's mapped buffer (zero intermediate memcpy!)
        float* __restrict__ dst = static_cast<float*>(exec_slots_[tensor.device_indices[0]].reduce_mapped);
        if (n == 2 && op == AllReduceOp::Mean) {
            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            float* __restrict__ dst1 = static_cast<float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            for (size_t k = 0; k < float_count; ++k) {
                const float v = (dst[k] + src[k]) * 0.5f;
                dst[k] = v;
                dst1[k] = v;
            }
        } else if (n == 2 && op == AllReduceOp::Sum) {
            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            float* __restrict__ dst1 = static_cast<float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            for (size_t k = 0; k < float_count; ++k) {
                const float v = dst[k] + src[k];
                dst[k] = v;
                dst1[k] = v;
            }
        } else if (n == 2 && op == AllReduceOp::Max) {
            const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            float* __restrict__ dst1 = static_cast<float*>(exec_slots_[tensor.device_indices[1]].reduce_mapped);
            for (size_t k = 0; k < float_count; ++k) {
                const float v = std::max(dst[k], src[k]);
                dst[k] = v;
                dst1[k] = v;
            }
        } else {
            for (size_t s = 1; s < n; ++s) {
                const float* __restrict__ src = static_cast<const float*>(exec_slots_[tensor.device_indices[s]].reduce_mapped);
                if (op == AllReduceOp::Max) {
                    for (size_t k = 0; k < float_count; ++k) {
                        dst[k] = std::max(dst[k], src[k]);
                    }
                } else {
                    for (size_t k = 0; k < float_count; ++k) {
                        dst[k] += src[k];
                    }
                }
            }
            if (op == AllReduceOp::Mean && n > 1) {
                const float inv = 1.0f / static_cast<float>(n);
                for (size_t k = 0; k < float_count; ++k) {
                    dst[k] *= inv;
                }
            }
            for (size_t s = 1; s < n; ++s) {
                std::memcpy(exec_slots_[tensor.device_indices[s]].reduce_mapped, dst, bytes);
            }
        }

        // 3. Parallel persistently mapped buffer -> GPU shard copy (cached CB avoids re-recording)
        run_parallel_on_workers([&](uint32_t i) {
            if (i >= n) return;
            const uint32_t d = tensor.device_indices[i];
            auto& dev = devices_->device(d);
            auto& slot = exec_slots_[d];

            if (slot.cached_ul_buf != tensor.buffers[i] || slot.cached_ul_bytes != bytes) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkResetCommandBuffer(slot.reduce_ul_cmd, 0);
                vkBeginCommandBuffer(slot.reduce_ul_cmd, &bi);
                VkBufferCopy reg{ 0, 0, bytes };
                vkCmdCopyBuffer(slot.reduce_ul_cmd, slot.reduce_buf, tensor.buffers[i], 1, &reg);
                vkEndCommandBuffer(slot.reduce_ul_cmd);
                slot.cached_ul_buf = tensor.buffers[i];
                slot.cached_ul_bytes = bytes;
            }

            vkResetFences(dev.device, 1, &slot.reduce_fence);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &slot.reduce_ul_cmd;
            VkResult r = VK_SUCCESS;
            {
                std::lock_guard<std::mutex> ql(*dev.transfer_mutex);
                r = vkQueueSubmit(dev.transfer_queue, 1, &si, slot.reduce_fence);
            }
            if (r == VK_SUCCESS) {
                r = vkWaitForFences(dev.device, 1, &slot.reduce_fence, VK_TRUE, UINT64_MAX);
            }
            res_arr[i] = r;
        });
        for (size_t i = 0; i < n; ++i) {
            if (res_arr[i] != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
        }
        return VKPOOL_OK;
    }

    if (partials_scratch_.size() < n) partials_scratch_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (partials_scratch_[i].size() < float_count) partials_scratch_[i].resize(float_count);
    }
    if (reduced_scratch_.size() < float_count) reduced_scratch_.resize(float_count);

    std::vector<VkResult> dl_res(n, VK_SUCCESS);
    run_parallel_on_workers([&](uint32_t i) {
        if (i < n) {
            dl_res[i] = transfer_->download_from_buffer(
                tensor.device_indices[i], tensor.buffers[i], 0, partials_scratch_[i].data(), bytes
            );
        }
    });
    for (VkResult r : dl_res) {
        if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
    }

    float* __restrict__ dst = reduced_scratch_.data();
    std::memcpy(dst, partials_scratch_[0].data(), bytes);
    for (size_t s = 1; s < n; ++s) {
        const float* __restrict__ src = partials_scratch_[s].data();
        if (op == AllReduceOp::Max) {
            for (size_t k = 0; k < float_count; ++k) {
                dst[k] = std::max(dst[k], src[k]);
            }
        } else {
            for (size_t k = 0; k < float_count; ++k) {
                dst[k] += src[k];
            }
        }
    }
    if (op == AllReduceOp::Mean && n > 1) {
        const float inv = 1.0f / static_cast<float>(n);
        for (size_t k = 0; k < float_count; ++k) {
            dst[k] *= inv;
        }
    }

    std::vector<VkResult> ul_res(n, VK_SUCCESS);
    run_parallel_on_workers([&](uint32_t i) {
        if (i < n) {
            ul_res[i] = transfer_->upload_to_buffer(
                tensor.device_indices[i], tensor.buffers[i], 0, dst, bytes
            );
        }
    });
    for (VkResult r : ul_res) {
        if (r != VK_SUCCESS) return VKPOOL_ERR_VULKAN;
    }

    return VKPOOL_OK;
}

} // namespace vkpool
